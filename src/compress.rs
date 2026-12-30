//! Multi-round prose/prompt compression workflow (`compress`) enforcing mandatory review before
//! approval and writing ONLY explicitly approved drafts via atomic content-CAS
//! [`BrokeredCasWritePort::fs_write_cas`].

mod cas;
mod model;
mod workflow;

pub use cas::{
    BrokeredCasWritePort, BrokeredCasWriteRequest, CasPublicationCapability, ConfinedCasRootConfig,
    ConfinedRootCasWriter, ContentCasPrecondition, DestinationCasPrecondition,
    SourceCasPrecondition,
};
pub use model::{
    CompressMetrics, CompressProtocolLedger, CompressRound, CompressStatus, LossEntry, LossManifest,
};
pub use workflow::{
    CompressConfig, CompressOutcome, CompressRequest, CompressWorkflow, DraftReviewerPort,
    ReviewPromptContext, ReviewerAction,
};
