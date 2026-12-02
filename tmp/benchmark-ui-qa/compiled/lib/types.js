"use strict";
// Hand-mirrored from server/protocol.py. Keep both in sync by hand.
Object.defineProperty(exports, "__esModule", { value: true });
exports.BATCH_N_PER_CELL = exports.BATCH_BUDGET = exports.VARIANTS = exports.LANE_METHODS = void 0;
exports.LANE_METHODS = [
    "full",
    "streaming_llm",
    "snapkv_unified",
    "centroid_merge",
    "sr_kv",
];
exports.VARIANTS = ["attribution", "aggregation"];
// Matches server/batch.py's BATCH_BUDGET/BATCH_N_PER_CELL_DEFAULT exactly -
// a single fixed demo budget (not PREREGISTRATION.md's pre-registered
// 0.1/0.15), 10 questions per variant.
exports.BATCH_BUDGET = 0.2;
exports.BATCH_N_PER_CELL = 10;
