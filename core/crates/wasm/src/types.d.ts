/** What the functions of this module take and return. The names are the ones of the stored results. */

/** Regularly spaced values: `start + index * step` */
export interface Grid { start: number; step: number; len: number }

/** An axis as it was measured: `host`, `damping_ratio` and `resonances.list` of the result of its test */
export interface Axis {
  host: string;
  damping_ratio: number;
  resonances: Resonance[];
}
export interface Resonance { freq: number; damping_ratio: number; gain: number; peak: number }

/** The result of the test of an axis: `Axis`, with `freqs`, `psd_sum`, `shapers` and `recommendations` too */
export interface AxisResult extends Axis {
  freqs: Grid;
  psd_sum: number[];
  shapers: { name: string; freq: number; vibrations: number; max_accel: number }[];
  recommendations: { purpose: "best" | "low_vibrations" | "performance"; shaper: string }[];
}

/** The input shaper of an axis. `shaper` is "none" without one. Without `damping_ratio`, the measured one is used */
export interface Filter { shaper: string; freq: number; damping_ratio?: number | null }

/** How the walls are printed: speed of the outer walls in mm/s, acceleration in mm/s² */
export interface Walls { speed: number; accel: number; square_corner_velocity: number }

export interface Limit { id: string; value: number; unit: Unit; guess: boolean }
export type Unit =
  "hz" | "mm" | "mm_per_s" | "mm_per_s2" | "um" | "um_per_mm" | "percent" | "part" | "times" | "count";

export interface ShaperEffect {
  amplitudes: number[];
  /** In seconds, around their mean */
  times: number[];
  /** In mm, at the acceleration of the walls */
  smoothing: number;
  max_accel: number | null;
}

export interface Ringing {
  /** In µm */
  um: number;
  /** The value to write. Null under the floor of the method: the ringing is then only "under" this floor */
  shown: number | null;
  /** The worst case: wall speed in mm/s, place of the resonances relative to the measured one, mm between two waves */
  speed: number;
  shift: number;
  wavelength: number;
  /** Height in µm from which these waves show in normal light */
  visible_from: number;
  hard_to_see: boolean;
}
export type Varied = "speed" | "accel" | "square_corner_velocity" | "freq";

export interface Filters {
  rows: FilterRow[];
  /** Among the shapers that cannot be ranked, the one that allows the highest acceleration */
  sharpest_of_ties: string | null;
}
export interface FilterRow extends Filter {
  ringing: Ringing;
  tie: boolean;
  notes: ("advised" | "current" | "fastest")[];
}
export interface FilterAdvice {
  filter: Filter;
  changed: boolean;
  current_vibrations: number;
  current_fits: boolean;
}

/** The result of the test of the motors. `vibration_metric` is the one of its `speeds_energy` */
export interface Motors {
  speeds: Grid;
  vibration_metric: number[];
  quiet_speeds: [number, number][];
  noisy_speeds: number[];
}
export interface MotorEnergies { angle: number; speeds: number[]; energies: number[] }
export interface SpeedAdvice {
  state: "quiet" | "noisy" | "between" | "not_measured";
  speed: number | null;
}

export interface Pair { before: number; after: number }
export interface AccelQuestion {
  /** Each measured axis with the shaper that it will have */
  axes: [Axis, Filter][];
  walls: Walls;
  /** In µm, at the acceleration of the walls then at the guide of the answer */
  corner_errors?: Pair | null;
}
export interface AccelAdvice {
  accel: number;
  reason: "not_measured" | "no_limit" | "close" | "sharp_up_to" | "needs_corner_errors" | "round_above" | "not_visible";
  guide: number;
}

export type Word = "same" | "too_close" | "better" | "worse";
export interface SettingsQuestion {
  ringing_x?: Pair & { same_shaper: boolean };
  ringing_y?: Pair & { same_shaper: boolean };
  corner_error?: Pair;
  noise?: Pair;
  print_time?: Pair;
}
export type SettingsAnswer = { [Name in keyof SettingsQuestion]-?: Word | null };

export type Quantity = "belts_score" | "motors_symmetry" | "peak_freq";
export interface Change { word: Word | null; variation: number }
export interface AxisState { peaks: number; ringing: number }
export interface AxisChange {
  word: Word;
  reason: "new_peak" | "fewer_peaks" | "more_ringing" | "less_ringing" | "too_close";
}
