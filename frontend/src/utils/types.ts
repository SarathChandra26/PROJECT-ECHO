export const MOVEMENT_CLASSES = [
  "Forward",
  "Backward",
  "Left",
  "Right",
  "Forward-left",
  "Forward-right",
  "Backward-left",
  "Backward-right",
  "Stay",
] as const;

export type MovementClassIndex = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

export type EnemyType = "scout" | "hunter" | "guardian";
export type AIMode = "traditional" | "lstm" | "hybrid";

export interface CoinLocation {
  id: number;
  name: string;
  x: number;
  z: number;
}

export const COIN_LOCATIONS: CoinLocation[] = [
  { id: 1, name: "Main St West", x: -10, z: 2 },
  { id: 2, name: "Main St Center", x: 0, z: -2 },
  { id: 3, name: "Main St East", x: 12, z: 4 },
  { id: 4, name: "Crossroad Hub", x: 26, z: -2 },
  { id: 5, name: "Warehouse Gate", x: -26, z: -26 },
  { id: 6, name: "Warehouse Core", x: -40, z: -34 },
  { id: 7, name: "Warehouse Terminal", x: -49, z: -51 },
  { id: 8, name: "Warehouse North", x: -34, z: -48 },
  { id: 9, name: "Combat West", x: -10, z: -28 },
  { id: 10, name: "Combat Neon Cover", x: 2, z: -31 },
  { id: 11, name: "Combat East", x: 14, z: -28 },
  { id: 12, name: "Combat North", x: 4, z: -45 },
  { id: 13, name: "Alley Bldg 1", x: -36, z: 26 },
  { id: 14, name: "Last Bldg SW", x: -44, z: 42 },
  { id: 15, name: "Alley Corridor", x: -20, z: 38 },
  { id: 16, name: "Alley Bldg 5", x: 12, z: 34 },
  { id: 17, name: "Last Bldg SE", x: 14, z: 50 },
  { id: 18, name: "Substation Entry", x: 38, z: 22 },
  { id: 19, name: "Silo Yard Rear", x: 46, z: 47 },
  { id: 20, name: "East Outpost", x: 46, z: -24 },
];

export interface DroneAssignment {
  drone: string; // "A".."H"
  coin_id: number;
  coin_name: string;
  x: number;
  z: number;
  confidence: number;
  source?: string;
}

export interface PathPoint {
  x: number;
  z: number;
}

export interface ColliderBox {
  id: string;
  x: number;
  y: number;
  z: number;
  hx: number;
  hy: number;
  hz: number;
  isCover?: boolean;
}

export interface MovementSample {
  session_id: string;
  round_id?: number;
  round_number: number;
  timestamp_ms: number;
  pos_x: number;
  pos_z: number;
  move_x: number;
  move_z: number;
  velocity: number;
  move_direction: MovementClassIndex;
  sprint_state: 0 | 1;
  jump_state: 0 | 1;
  dodge_state: 0 | 1;
  nearest_enemy_dist: number;
  nearest_cover_dist: number;
  next_movement_label?: MovementClassIndex;
}

export interface PredictionResult {
  model_loaded: boolean;
  predicted_class: MovementClassIndex;
  predicted_label: string;
  confidence: number;
  probabilities: number[];
  predicted_coin_id: number;
  predicted_coin_name: string;
  coin_confidence: number;
  predicted_pos: { x: number; z: number };
  drone_assignments: DroneAssignment[];
  model_version: number;
  prediction_id: number | null;
  reason?: string;
}

export interface EpochHistoryEntry {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_accuracy: number;
  val_coin_accuracy?: number;
}

export interface TrainingRunMetadata {
  session_id?: string | null;
  round_number: number;
  model_version: number;
  created_at: string;
  dataset_size: number;
  num_sequences: number;
  train_size: number;
  val_size: number;
  test_size?: number;
  epochs_trained: number;
  best_epoch: number;
  final_train_loss: number;
  final_val_loss: number;
  best_val_loss: number;
  lstm_accuracy: number;
  lstm_precision: number;
  lstm_recall: number;
  lstm_f1: number;
  baseline_freq_accuracy: number;
  baseline_rule_accuracy: number;
  lstm_coin_accuracy?: number;
  baseline_coin_accuracy?: number;
  lstm_spatial_error_m?: number;
  baseline_spatial_error_m?: number;
  visited_coin_route?: number[];
  drone_assignments?: DroneAssignment[];
  confusion_matrix: number[][];
  history: EpochHistoryEntry[];
  class_distribution: Record<string, number>;
}

export interface TrainingStatusResponse {
  status: "idle" | "running" | "completed" | "failed" | "insufficient_data";
  current_epoch: number;
  total_epochs: number;
  train_loss: number | null;
  val_loss: number | null;
  val_accuracy: number | null;
  history: EpochHistoryEntry[];
  dataset_size: number;
  num_sequences: number;
  message: string;
  error: string | null;
  latest_result: TrainingRunMetadata | null;
}

export interface PredictionRecord {
  id: number;
  round_number: number;
  timestamp_ms: number;
  predicted_class: number;
  confidence: number;
  actual_class: number | null;
  is_correct: number | null;
  model_version: number;
}

export interface RoundSummaryRecord {
  id: number;
  session_id: string;
  round_number: number;
  outcome: string | null;
  survival_time_sec: number;
  enemies_defeated: number;
  samples_collected: number;
  ai_mode: string;
}

export interface MetricsPayload {
  model_status: {
    model_loaded: boolean;
    model_version: number;
    sequence_length: number;
    created_at: string | null;
    drone_assignments?: DroneAssignment[];
    visited_coin_route?: number[];
  };
  total_records: number;
  total_records_all: number;
  latest_training: TrainingRunMetadata | null;
  training_history: TrainingRunMetadata[];
  prediction_stats: {
    total_predictions: number;
    evaluated_predictions: number;
    correct_predictions: number;
    live_accuracy: number;
    recent: PredictionRecord[];
    per_round: Array<{
      round_number: number;
      total: number;
      evaluated: number;
      correct: number;
      accuracy: number;
      avg_confidence: number;
    }>;
  };
  movement_frequency: Record<string, number>;
  rounds: RoundSummaryRecord[];
}

export interface GameSettings {
  mouseSensitivity: number;
  masterVolume: number;
  sfxVolume: number;
  shadowsEnabled: boolean;
  aiDemoMode: "auto" | AIMode;
}

export interface HUDState {
  health: number;
  maxHealth: number;
  stamina: number;
  maxStamina: number;
  ammo: number;
  maxAmmo: number;
  reserveAmmo: number;
  isReloading: boolean;
  roundNumber: number;
  roundTitle: string;
  aiMode: AIMode;
  enemiesAlive: number;
  enemiesTotal: number;
  enemiesDefeated: number;
  coinsCollected: number;
  coinsTotal: number;
  playerPosX: number;
  playerPosZ: number;
  survivalTimeSec: number;
  samplesCollected: number;
  backendConnected: boolean;
  modelLoaded: boolean;
  modelVersion: number;
  lastObservedLabel: string;
  predictedLabel: string;
  predictionConfidence: number;
  predictedCoinId: number;
  predictedCoinName: string;
  coinConfidence: number;
  droneGuardSummary: string;
  liveAccuracy: number;
  evaluatedPredictions: number;
  hitMarkerTimer: number;
  damageFlashTimer: number;
}
