//! Semantic judge-guided codebase search (`jfind`): lexical prior ranking, byte-bounded
//! verbatim passage windowing, sketch routing, and pluggable passage judgment.

mod judge;
mod lexical;
mod tool;

pub use judge::{
    BrokeredHttpJudge, BrokeredHttpJudgeConfig, JudgeDnsResolver, JudgeFilenameCandidate,
    JudgeScores, JudgeSketchCard, JudgeUsage, LexicalFallbackJudge, PassageJudgePort,
    StaticJudgeDnsResolver, TokioJudgeDnsResolver, is_forbidden_ip, validate_judge_endpoint_url,
};
pub use lexical::{HeatRange, LexicalPriorRanker, Passage, RankedFile};
pub use tool::{
    JFIND_TOOL_ID, JfindConfig, JfindCoverage, JfindHit, JfindResult, JfindStats, JfindTool,
    LexicalFallbackMatch,
};
