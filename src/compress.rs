//! Multi-round prose/prompt compression workflow (`compress`) enforcing mandatory review before
//! approval and writing ONLY explicitly approved drafts via [`oms_sdk::HostCapProxy::fs_write`].

mod model;
mod workflow;

pub use model::{
    CompressMetrics, CompressProtocolLedger, CompressRound, CompressStatus, LossEntry, LossManifest,
};
pub use workflow::{
    CompressConfig, CompressOutcome, CompressRequest, CompressWorkflow, DraftReviewerPort,
    ReviewPromptContext, ReviewerAction,
};
