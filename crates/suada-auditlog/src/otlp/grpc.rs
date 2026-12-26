//! OTLP over gRPC.

use std::sync::{Mutex, PoisonError};

use opentelemetry_proto::tonic::collector::logs::v1::logs_service_client::LogsServiceClient;
use opentelemetry_proto::tonic::collector::logs::v1::{
    ExportLogsServiceRequest, ExportLogsServiceResponse,
};
use tonic::codec::CompressionEncoding;
use tonic::metadata::{AsciiMetadataKey, AsciiMetadataValue, MetadataMap};
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint, Identity};
use tonic::{Code, Request};

use super::{Failure, OtlpError, OtlpSinkBuilder, Retry, config, excerpt};
use crate::error::Error;

#[derive(Debug)]
pub(super) struct Grpc {
    endpoint: Endpoint,
    /// Never held across an await.
    client: Mutex<LogsServiceClient<Channel>>,
    gzip: bool,
    metadata: MetadataMap,
}

impl Grpc {
    pub(super) fn new(settings: &OtlpSinkBuilder, secure: bool) -> Result<Self, Error> {
        // The channel's worker is spawned when it is made.
        tokio::runtime::Handle::try_current().map_err(|_| Error::NoRuntime)?;
        let mut endpoint = Endpoint::from_shared(settings.endpoint.clone())
            .map_err(|err| config("endpoint", err))?;
        if secure {
            let mut tls = ClientTlsConfig::new();
            tls = match &settings.tls.ca {
                Some(pem) => tls.ca_certificate(Certificate::from_pem(pem)),
                None => tls.with_native_roots(),
            };
            if let Some((certificate, key)) = &settings.tls.identity {
                tls = tls.identity(Identity::from_pem(certificate, key));
            }
            endpoint = endpoint
                .tls_config(tls)
                .map_err(|_| config("tls", "a certificate or key cannot be used"))?;
        }
        let mut metadata = MetadataMap::new();
        for (name, value) in &settings.headers {
            let key = AsciiMetadataKey::from_bytes(name.to_ascii_lowercase().as_bytes())
                .map_err(|_| config("header", "a name is not valid"))?;
            let mut value: AsciiMetadataValue = value
                .parse()
                .map_err(|_| config("header", format_args!("the value of {key} is not valid")))?;
            value.set_sensitive(true);
            metadata.insert(key, value);
        }
        let client = Mutex::new(client(&endpoint, settings.gzip));
        Ok(Self {
            endpoint,
            client,
            gzip: settings.gzip,
            metadata,
        })
    }

    /// Leaves the connection for a new one. A balancer that dropped it
    /// says nothing, and the channel would go on using it: a call that gets
    /// no answer ends only itself. Pings would tell too, but collectors
    /// refuse clients that ping often.
    pub(super) fn reconnect(&self) {
        let mut current = self.client.lock().unwrap_or_else(PoisonError::into_inner);
        *current = client(&self.endpoint, self.gzip);
    }

    pub(super) async fn export(
        &self,
        request: &ExportLogsServiceRequest,
    ) -> Result<ExportLogsServiceResponse, Failure> {
        // Tonic encodes and compresses inside the call, so for each attempt
        // and on this thread: about 15 ms for a full batch (1 MiB) with
        // gzip, which is off by default.
        let mut request = Request::new(request.clone());
        *request.metadata_mut() = self.metadata.clone();
        // A clone shares the connection.
        let mut client = {
            let current = self.client.lock().unwrap_or_else(PoisonError::into_inner);
            current.clone()
        };
        match client.export(request).await {
            Ok(response) => Ok(response.into_inner()),
            Err(status) => {
                let retry = retry_for(status.code());
                let error = if std::error::Error::source(&status).is_some() {
                    OtlpError::Transport(Box::new(status))
                } else {
                    OtlpError::Refused {
                        status: format!("{:?}", status.code()),
                        message: excerpt(status.message()),
                    }
                };
                Err(Failure { error, retry })
            }
        }
    }
}

fn client(endpoint: &Endpoint, gzip: bool) -> LogsServiceClient<Channel> {
    let client = LogsServiceClient::new(endpoint.connect_lazy());
    if gzip {
        // Collectors answer in kind, and tonic refuses a compressed answer
        // it was not told to expect: a stored record would read as lost.
        client
            .send_compressed(CompressionEncoding::Gzip)
            .accept_compressed(CompressionEncoding::Gzip)
    } else {
        client
    }
}

/// The codes OTLP says to retry. It asks for `ResourceExhausted` only with
/// a hint; without one it is still worth the few tries made here. `Unknown`
/// is what a lost connection reads as.
const fn retry_for(code: Code) -> Retry {
    match code {
        Code::Aborted
        | Code::Cancelled
        | Code::DataLoss
        | Code::DeadlineExceeded
        | Code::OutOfRange
        | Code::ResourceExhausted
        | Code::Unavailable
        | Code::Unknown => Retry::Backoff,
        _ => Retry::Never,
    }
}
