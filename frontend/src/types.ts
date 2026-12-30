export interface PairPredictionResponse {
  status: string;
  abstained: boolean;
  missing_modalities: string[];
  mode: string;
  label_id: number | null;
  label_name: string;
  verdict: string;
  status_color: 'green' | 'red' | 'amber';
  is_uncertain: boolean;
  calibrated_mismatch_probability: number | null;
  uncalibrated_mismatch_probability: number | null;
  match_likelihood_pct: number | null;
  raw_logit: number | null;
  cosine_similarity: number | null;
  cosine_threshold_tau: number | null;
  temperature: number | null;
  decision_threshold: number | null;
  uncertain_band: number[] | null;
  image_topic: string | null;
  headline_topic: string | null;
  topic_agreement: number | null;
  model_id: string;
  model_version: string;
  checkpoint_sha256: string | null;
  latency_ms: number;
  interpretation_notice: string;
}

export interface AuxiliaryControlResponse {
  status: string;
  mode: string;
  legitimate_pair_consistency: boolean;
  abstained_from_pair_verdict: boolean;
  predicted_mismatch_risk: number;
  predicted_label_name: string;
  model_id: string;
  checkpoint_sha256: string | null;
  latency_ms: number;
  warning_notice: string;
}

export interface HealthResponse {
  status: string;
  ready: boolean;
  bundle_version: string;
  clip_model_name: string;
  clip_revision: string;
  primary_model_id: string;
  checkpoint_sha256: string | null;
  trained_protocol: string | null;
  calibration_temperature: number | null;
  decision_threshold: number | null;
  uncertain_band: (number | null)[];
  auxiliary_controls_ready: {
    text_only: boolean;
    image_only: boolean;
  };
  device: string;
  device_name: string;
}

export interface DemoPreset {
  id: string;
  title: string;
  caption: string;
  image_file: string;
  category: string;
  image_url: string;
}

export interface MetricStats {
  mean: number;
  std: number;
}

export interface ModelComparisonRow {
  model_id: string;
  name: string;
  category: string;
  legitimate_pair_judgement: boolean;
  n_seeds: number;
  accuracy?: MetricStats;
  macro_f1?: MetricStats;
  pos_precision?: MetricStats;
  pos_recall?: MetricStats;
  pos_f1?: MetricStats;
  roc_auc?: MetricStats;
  pr_auc?: MetricStats;
  brier_score?: MetricStats;
  ece?: MetricStats;
  representative_latency_ms?: number;
  representative_confusion_matrix: {
    labels: string[];
    matrix: number[][];
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
}

export interface ExperimentsSummary {
  positive_class_convention: string;
  audit_summary: {
    dataset_audit: {
      initial_rows: number;
      retained_rows: number;
      exclusion_funnel: { stage: string; remaining: number; excluded: number }[];
      label_distribution: { matched_0: number; mismatched_1: number };
      uniqueness: {
        unique_caption_ids: number;
        unique_image_ids: number;
        unique_caption_hashes: number;
        unique_image_md5: number;
        reused_captions: number;
        reused_images: number;
      };
    };
    protocol_a_leakage_audit: {
      leakage_detected: boolean;
      overlap_by_identity: Record<string, { train_val_overlap: number; train_test_overlap: number; val_test_overlap: number; unique_leaked_identities: number }>;
      split_class_balance: Record<string, { count: number; matched_0: number; mismatched_1: number; mismatch_rate: number }>;
    };
    protocol_b_leakage_audit: {
      leakage_detected: boolean;
      overlap_by_identity: Record<string, { train_val_overlap: number; train_test_overlap: number; val_test_overlap: number; unique_leaked_identities: number }>;
      split_class_balance: Record<string, { count: number; matched_0: number; mismatched_1: number; mismatch_rate: number }>;
    };
    split_terminology_note: string;
  };
  protocol_a_comparison: ModelComparisonRow[];
  protocol_b_comparison: ModelComparisonRow[];
  calibration_comparison: Record<string, {
    temperature: number;
    val_nll_before: number;
    val_nll_after: number;
    test_uncalibrated: { ece: number; confidence_ece: number; brier_score: number; nll: number };
    test_calibrated: { ece: number; confidence_ece: number; brier_score: number; nll: number };
  }>;
  cosine_separation_protocol_b: {
    mean_matched: number;
    mean_mismatched: number;
    gap: number;
  };
  error_analysis_overview: {
    total_test_samples: number;
    total_errors: number;
    false_positive_count: number;
    false_negative_count: number;
    error_tag_frequencies: Record<string, number>;
    sample_false_negatives: ErrorSample[];
    sample_false_positives: ErrorSample[];
  };
}

export interface ErrorSample {
  pair_id: string;
  caption: string;
  image_path: string;
  topic: string;
  mismatch_type: string;
  true_label: number;
  pred_label: number;
  calibrated_mismatch_prob: number;
  clip_cosine_similarity: number;
  error_type: string;
  tags: string[];
}
