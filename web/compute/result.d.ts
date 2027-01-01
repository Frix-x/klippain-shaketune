/** The results of the core. Written by tools/result_types.py from the references of the core: do not edit. */

export interface Grid { start: number; step: number; len: number }
export interface Subject { type: string; value?: unknown }
export interface Finding {
  id: string;
  severity: "error" | "warning" | "info";
  confidence: "low" | "medium" | "high";
  subject: string | null;
  values: { [name: string]: number };
  marks: { panel: string; from: number; to: number }[];
}
/** What the recording says of the printer and of the test. Every field can be missing */
export interface Context {
  host?: string | null;
  printer?: { kinematics?: string; host_version?: string; [name: string]: unknown } | null;
  sensor?: { name?: string; axes_map?: string; [name: string]: unknown } | null;
  test?: { kind?: string; [name: string]: unknown } | null;
  [name: string]: unknown;
}

export interface AxesMapResult {
  checks_run: string[];
  context: Context;
  core_version: string;
  data: {
    axes_map: string;
    euler_angles: number[];
    extrapolated_axis: string | null;
    gravity: number;
    kind: "axes_map";
    movements: {
      accelerations: {
        x: number[];
        y: number[];
        z: number[];
      };
      angle_error: number;
      confidence: number;
      detected_direction: number[];
      gravity: number;
      measured_direction: number[];
      noise_level: number;
      peak_times: number[];
      peak_velocities: number[];
      times: Grid;
      velocities: {
        x: number[];
        y: number[];
        z: number[];
      };
    }[];
    noise: string;
    noise_level: number;
    rotation_matrix: number[][];
    warnings: string[];
  };
  findings: Finding[];
  parameters: {
    accel: number;
    current_axes_map: unknown;
    kind: "axes_map";
  };
  quality: {
    lost: number;
    overflows: number;
    total: number;
    unused_measurements: number;
  };
  schema: number;
  summary: {
    gravity: number;
    noise_level: number;
  };
  truncated: boolean;
  unknown_parameters: string[];
  warnings: string[];
}

export interface BeltsResult {
  checks_run: string[];
  context: Context;
  core_version: string;
  data: {
    belts: {
      belt: string;
      peaks: number[];
      psd: number[];
      unpaired_peaks: number[];
    }[];
    comparison: {
      good_zone: {
        decay: number;
        height: number;
      };
      mismatch: number;
      overlap: number;
      score: number;
      score_level: string;
      strength_ratio: number;
      stronger_belt: string | null;
    };
    freqs: Grid;
    kind: "belts";
    paired_peaks: {
      amplitude_delta: number;
      freq_delta: number;
      positions: number[];
    }[];
    weak_threshold: number;
  };
  findings: Finding[];
  parameters: {
    kind: "belts";
    kinematics: string;
    max_freq: number;
  };
  quality: {
    lost: number;
    overflows: number;
    total: number;
    unused_measurements: number;
  };
  schema: number;
  summary: {
    belts_score: number;
    belts_strength_ratio: number;
  };
  truncated: boolean;
  unknown_parameters: string[];
  warnings: string[];
}

export interface InputShaperResult {
  checks_run: string[];
  context: Context;
  core_version: string;
  data: {
    constant_tone: {
      fan: boolean | null;
      freq: number;
      near_main_peak: boolean;
      ratio: number;
    };
    damping_ratio: number;
    detection_threshold: number;
    effect_peaks: {
      freq: number;
      index: number;
    }[];
    effect_threshold: number;
    freqs: Grid;
    host: string;
    host_verified: boolean;
    kind: "input_shaper";
    main_peak: number;
    main_resonance: number;
    peaks: number[];
    psd_sum: number[];
    psd_x: number[];
    psd_y: number[];
    psd_z: number[];
    recommendations: {
      freq: number;
      purpose: string;
      shaper: string;
    }[];
    resonances: {
      damping_measured: boolean;
      list: {
        damping_ratio: number;
        freq: number;
        gain: number;
        peak: number;
      }[];
      origin: string;
    };
    shapers: {
      choice: {
        against: string | null;
        reason: string;
      };
      filtered_psd: number[];
      freq: number;
      freqs: Grid;
      max_accel: number;
      name: string;
      response: number[];
      score: number;
      smoothing: number;
      vibrations: number;
    }[];
    spectrogram: {
      columns: number;
      levels: string;
      log_max: number;
      log_min: number;
      rows: number;
    };
    subject: Subject;
    times: Grid;
  };
  findings: Finding[];
  parameters: {
    host: unknown;
    kind: "input_shaper";
    max_freq: number;
    max_smoothing: unknown;
    square_corner_velocity: number;
  };
  quality: {
    lost: number;
    overflows: number;
    total: number;
    unused_measurements: number;
  };
  schema: number;
  summary: {
    damping_ratio: number;
    main_resonance: number;
  };
  truncated: boolean;
  unknown_parameters: string[];
  warnings: string[];
}

export interface StaticFrequencyResult {
  checks_run: string[];
  context: Context;
  core_version: string;
  data: {
    energy: number[];
    freqs: Grid;
    kind: "static_frequency";
    spectrogram: {
      columns: number;
      levels: string;
      log_max: number;
      log_min: number;
      rows: number;
    };
    subject: Subject;
    times: Grid;
  };
  findings: Finding[];
  parameters: {
    kind: "static_frequency";
    max_freq: number;
  };
  quality: {
    lost: number;
    overflows: number;
    total: number;
    unused_measurements: number;
  };
  schema: number;
  summary: { [name: string]: unknown };
  truncated: boolean;
  unknown_parameters: string[];
  warnings: string[];
}

export interface VibrationsProfileResult {
  checks_run: string[];
  context: Context;
  core_version: string;
  data: {
    angle_profiles: {
      angle: number;
      energies: number[];
    }[];
    angles: Grid;
    angles_energy: number[];
    freqs: Grid;
    global_motor_profile: number[];
    good_angles: {
      end: number;
      energy: number;
      start: number;
    }[];
    good_speeds: {
      end: number;
      energy: number;
      start: number;
    }[];
    has_low_frequency_vibrations: boolean;
    kind: "vibrations_profile";
    motor_energies: {
      angle: number;
      energies: number[];
      speeds: number[];
    }[];
    motor_profiles: {
      angle: number;
      psd: number[];
    }[];
    motor_resonance: {
      damping_ratio: number;
      freq: number;
      index: number;
    };
    motors_on_diagonals: boolean;
    noisy_speeds: number[];
    only_steady_speeds: boolean;
    quiet_speeds: number[][];
    speed_peaks: number[];
    speeds: Grid;
    speeds_energy: {
      max: number[];
      min: number[];
      variance: number[];
      vibration_metric: number[];
    };
    symmetry: number;
  };
  findings: Finding[];
  parameters: {
    kind: "vibrations_profile";
    kinematics: string;
    max_freq: number;
  };
  quality: {
    lost: number;
    overflows: number;
    total: number;
    unused_measurements: number;
  };
  schema: number;
  summary: {
    motors_resonance: number;
    motors_symmetry: number;
  };
  truncated: boolean;
  unknown_parameters: string[];
  warnings: string[];
}

export type Result = AxesMapResult | BeltsResult | InputShaperResult | StaticFrequencyResult | VibrationsProfileResult;

export type Kind = "axes_map" | "belts" | "input_shaper" | "static_frequency" | "vibrations_profile";
