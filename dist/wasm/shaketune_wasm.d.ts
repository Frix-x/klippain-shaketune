/* tslint:disable */
/* eslint-disable */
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



/**
 * The acceleration to print with. Going down needs two corner errors from the simulation: the answer asks for them
 */
export function advised_accel(question: AccelQuestion): AccelAdvice;

/**
 * The shaper to use on an axis, which is the one of the printer when it still fits
 */
export function advised_filter(result: AxisResult, current: Filter): FilterAdvice;

/**
 * What the motors do at a wall speed, and the closest quiet speed
 */
export function advised_speed(motors: Motors, speed: number): SpeedAdvice;

/**
 * True when the method cannot tell two ringings in µm apart
 */
export function alike(first: number, second: number, same_shaper: boolean): boolean;

/**
 * Analyze the content of a recording, and return its result
 */
export function analyze(recording: Uint8Array | number[], parameters: string): string;

/**
 * An axis at two dates
 */
export function compare_axes(before: AxisState, after: AxisState): AxisChange;

/**
 * Two settings compared, from what the page measured with each of them
 */
export function compare_settings(question: SettingsQuestion): SettingsAnswer;

/**
 * A value at two dates, against its variation in the tests repeated without a change of the machine
 */
export function compare_values(quantity: Quantity, before: number, after: number, repeats: Float64Array | number[]): Change;

/**
 * The energies of the result of the motors, which does not store them: one row for each angle, with one value for
 * each speed
 */
export function energies_map(motor_energies: [MotorEnergies, MotorEnergies], speeds: Grid, angles: Grid): Float32Array;

/**
 * Every shaper of an axis with the ringing that it leaves, and the ones that cannot be ranked
 */
export function filters(result: AxisResult, current: Filter, walls: Walls, peak?: number | null): Filters;

/**
 * Every number that decides something, for the help of the page
 */
export function limits(): Limit[];

/**
 * Noise of the motors at a speed, in percent of the noisiest one. Nothing outside of the measured speeds
 */
export function noise_at(motors: Motors, speed: number): number | undefined;

/**
 * The ringing of an axis, as a worst case. `peak`: the position of one peak, to have it alone
 */
export function ringing(axis: Axis, filter: Filter, walls: Walls, peak?: number | null): Ringing;

/**
 * The curve of a ruler: the ringing in µm for each value of one setting
 */
export function ringing_curve(axis: Axis, filter: Filter, walls: Walls, peak: number | null | undefined, varied: Varied, values: Float64Array | number[]): Float64Array;

/**
 * The pulses of a shaper as the host applies them, its smoothing and its highest acceleration
 */
export function shaper(axis: Axis, filter: Filter, walls: Walls): ShaperEffect;

/**
 * Part of the vibrations that a shaper leaves at each frequency, from 0 to 1
 */
export function shaper_response(axis: Axis, filter: Filter, freqs: Float64Array | number[]): Float64Array;

/**
 * What this module reads and writes, as the `version` command of the program
 */
export function version(): string;

/**
 * Part of the measured vibrations that a shaper leaves, from 0 to 1
 */
export function vibrations_left(result: AxisResult, filter: Filter): number;

/**
 * The wall behind a corner: its distance to the ideal line in µm, at each distance in mm. `walls.speed` and `shift`
 * are the ones of the condition to draw, such as the worst case of `ringing`
 */
export function wall(axis: Axis, filter: Filter, walls: Walls, peak: number | null | undefined, shift: number, distances: Float64Array | number[]): Float64Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly advised_accel: (a: any) => [number, number, number];
    readonly advised_filter: (a: any, b: any) => [number, number, number];
    readonly advised_speed: (a: any, b: number) => [number, number, number];
    readonly alike: (a: number, b: number, c: number) => number;
    readonly analyze: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly compare_axes: (a: any, b: any) => [number, number, number];
    readonly compare_settings: (a: any) => [number, number, number];
    readonly compare_values: (a: any, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly energies_map: (a: any, b: any, c: any) => [number, number, number, number];
    readonly filters: (a: any, b: any, c: any, d: number) => [number, number, number];
    readonly limits: () => [number, number, number];
    readonly noise_at: (a: any, b: number) => [number, number, number, number];
    readonly ringing: (a: any, b: any, c: any, d: number) => [number, number, number];
    readonly ringing_curve: (a: any, b: any, c: any, d: number, e: any, f: number, g: number) => [number, number, number, number];
    readonly shaper: (a: any, b: any, c: any) => [number, number, number];
    readonly shaper_response: (a: any, b: any, c: number, d: number) => [number, number, number, number];
    readonly version: () => [number, number];
    readonly vibrations_left: (a: any, b: any) => [number, number, number];
    readonly wall: (a: any, b: any, c: any, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
