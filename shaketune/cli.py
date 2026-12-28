import argparse
from pathlib import Path

from .graph_creators import create_graph
from .helpers.stdata import load_measurements
from .shaketune_config import ShakeTuneConfig


def add_common_arguments(parser):
    """Helper function to add common arguments to all subparsers."""
    parser.add_argument('-o', '--output', required=True, help='Output filename')
    parser.add_argument('files', nargs='+', help='Input data files (.csv or .stdata)')
    parser.add_argument('--max_freq', type=float, help='Maximum frequency to graph')
    parser.add_argument('--dpi', type=int, help='DPI value to use for the graph')


def get_graph_options(graph_type, args):
    """Helper function to get the options of a graph based on its type and the command line arguments."""
    options = {}
    if graph_type == 'axes map':
        options |= {'accel': args.accel, 'current_axes_map': args.axes_map}
    elif graph_type == 'static frequency':
        options |= {'accel_per_hz': args.accel_per_hz, 'freq': args.frequency, 'duration': args.duration}
    elif graph_type == 'belts comparison':
        options |= {
            'kinematics': args.kinematics,
            'test_params': (args.mode, None, None, args.accel_per_hz, None, args.sweeping_accel, args.sweeping_period),
            'max_scale': args.max_scale,
        }
    elif graph_type == 'input shaper':
        options |= {
            'scv': args.scv,
            'max_smoothing': args.max_smoothing,
            'test_params': (args.mode, None, None, args.accel_per_hz, None, args.sweeping_accel, args.sweeping_period),
            'max_scale': args.max_scale,
        }
    elif graph_type == 'vibrations profile':
        options |= {'kinematics': args.kinematics, 'accel': args.accel}

    return options


def main():
    parser = argparse.ArgumentParser(description='Shake&Tune command line interface')
    subparsers = parser.add_subparsers(dest='graph_type', help='Type of graph to create')

    # Static frequency graph parser
    static_freq_parser = subparsers.add_parser('static_freq', help='Create static frequency graph')
    add_common_arguments(static_freq_parser)
    static_freq_parser.add_argument('--accel_per_hz', type=float, help='Accel per Hz used during the measurement')
    static_freq_parser.add_argument('--frequency', type=float, help='Maintained frequency of the measurement')
    static_freq_parser.add_argument('--duration', type=float, help='Duration of the measurement')

    # Axes map detection graph parser
    axes_map_parser = subparsers.add_parser('axes_map', help='Create axes map detection graph')
    add_common_arguments(axes_map_parser)
    axes_map_parser.add_argument('--accel', required=True, type=float, help='Accel value used for the measurement')
    axes_map_parser.add_argument(
        '--axes_map',
        type=str,
        help='Existing axes_map config to invert. Use = syntax when value starts with "-" (e.g., --axes_map="-y,x,z")',
    )

    # Belts graph parser
    belts_parser = subparsers.add_parser('belts', help='Create belts comparison graph')
    add_common_arguments(belts_parser)
    belts_parser.add_argument('-k', '--klipper_dir', default='~/klipper', help='Main klipper directory')
    belts_parser.add_argument('--kinematics', help='Machine kinematics configuration')
    belts_parser.add_argument('--mode', type=str, help='Mode of the test used during the measurement')
    belts_parser.add_argument('--accel_per_hz', type=float, help='Accel per Hz used during the measurement')
    belts_parser.add_argument(
        '--sweeping_accel', type=float, help='Accel used during the sweeping test (if sweeping was used)'
    )
    belts_parser.add_argument(
        '--sweeping_period', type=float, help='Sweeping period used during the sweeping test (if sweeping was used)'
    )
    belts_parser.add_argument(
        '--max_scale', type=lambda x: int(float(x)), help='Maximum energy value to scale the belts graph'
    )

    # Input Shaper graph parser
    shaper_parser = subparsers.add_parser('input_shaper', help='Create input shaper graph')
    add_common_arguments(shaper_parser)
    shaper_parser.add_argument('-k', '--klipper_dir', default='~/klipper', help='Main klipper directory')
    shaper_parser.add_argument('--scv', type=float, default=5.0, help='Square corner velocity')
    shaper_parser.add_argument('--max_smoothing', type=float, help='Maximum shaper smoothing to allow')
    shaper_parser.add_argument('--mode', type=str, help='Mode of the test used during the measurement')
    shaper_parser.add_argument('--accel_per_hz', type=float, help='Accel per Hz used during the measurement')
    shaper_parser.add_argument(
        '--sweeping_accel', type=float, help='Accel used during the sweeping test (if sweeping was used)'
    )
    shaper_parser.add_argument(
        '--sweeping_period', type=float, help='Sweeping period used during the sweeping test (if sweeping was used)'
    )
    shaper_parser.add_argument(
        '--max_scale', type=lambda x: int(float(x)), help='Maximum energy value to scale the input shaper graph'
    )

    # Vibrations graph parser
    vibrations_parser = subparsers.add_parser('vibrations', help='Create vibrations profile graph')
    add_common_arguments(vibrations_parser)
    vibrations_parser.add_argument('-k', '--klipper_dir', default='~/klipper', help='Main klipper directory')
    vibrations_parser.add_argument('--kinematics', required=True, default='cartesian', help='Used kinematics')
    vibrations_parser.add_argument('--accel', type=int, help='Accel value to be printed on the graph')

    args = parser.parse_args()

    if args.graph_type is None:
        parser.print_help()
        exit(1)

    graph_type_map = {
        'static_freq': 'static frequency',
        'axes_map': 'axes map',
        'belts': 'belts comparison',
        'input_shaper': 'input shaper',
        'vibrations': 'vibrations profile',
    }
    graph_type = graph_type_map[args.graph_type]

    # Load configuration
    dummy_config = ShakeTuneConfig()
    if args.dpi is not None:
        dummy_config.dpi = args.dpi
    if args.max_freq is not None:
        if graph_type == 'vibrations profile':
            dummy_config.max_freq_vibrations = args.max_freq
        else:
            dummy_config.max_freq = args.max_freq

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    klipper_dir = getattr(args, 'klipper_dir', None)
    klippy_dir = Path(klipper_dir).expanduser() / 'klippy' if klipper_dir else None

    print(f'Creating {graph_type} graph...')
    create_graph(
        graph_type,
        dummy_config,
        output,
        load_measurements([Path(f) for f in args.files]),
        get_graph_options(graph_type, args),
        klippy_dir,
    )
    print('...done!')


if __name__ == '__main__':
    main()
