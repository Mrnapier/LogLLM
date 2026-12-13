import argparse
import os

import pandas as pd

try:
    from prepareData.helper import sliding_window, fixedSize_window, structure_log
except ImportError:
    from helper import sliding_window, fixedSize_window, structure_log

DATASET_DEFAULTS = {
    "bgl": {"log_name": "BGL.log", "start_line": 0, "end_line": None},
    "liberty": {"log_name": "Liberty.log", "start_line": 40000000, "end_line": 45000000},
    "thunderbird": {"log_name": "Thunderbird.log", "start_line": 160000000, "end_line": 170000000},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare fixed-size window train/test CSVs for BGL/Liberty/Thunderbird.")
    parser.add_argument("--dataset", type=str, default=None, choices=["BGL", "Liberty", "Thunderbird"], help="Optional preset for log_name and start/end lines.")
    parser.add_argument("--data_dir", type=str, default=r"/mnt/public/gw/SyslogData/BGL", help="Directory containing raw log file.")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (defaults to --data_dir).")
    parser.add_argument("--log_name", type=str, default=None, help="Log file name inside --data_dir.")
    parser.add_argument("--start_line", type=int, default=None, help="Start line index (0-based).")
    parser.add_argument("--end_line", type=int, default=None, help="End line index (exclusive).")
    parser.add_argument("--window_size", type=int, default=100)
    parser.add_argument("--step_size", type=int, default=100)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    preset = DATASET_DEFAULTS.get(args.dataset.lower()) if args.dataset else None
    data_dir = args.data_dir
    output_dir = args.output_dir or data_dir
    log_name = args.log_name or (preset["log_name"] if preset else "BGL.log")
    start_line = args.start_line if args.start_line is not None else (preset["start_line"] if preset else 0)
    end_line = args.end_line if args.end_line is not None else (preset["end_line"] if preset else None)

    log_path = os.path.join(data_dir, log_name)
    if not os.path.isfile(log_path):
        raise FileNotFoundError(f"Log file not found: {log_path}")
    os.makedirs(output_dir, exist_ok=True)

    window_size = args.window_size
    step_size = args.step_size

    if 'thunderbird' in log_name.lower() or 'spirit' in log_name.lower() or 'liberty' in log_name.lower():
        log_format = '<Label> <Id> <Date> <Admin> <Month> <Day> <Time> <AdminAddr> <Content>'   # thunderbird, spirit, liberty
    elif 'bgl' in log_name.lower():
        log_format = '<Label> <Id> <Date> <Code1> <Time> <Code2> <Component1> <Component2> <Level> <Content>'  # bgl
    else:
        raise Exception('missing valid log format')
    print(f'Auto log_format: {log_format}')
    print(f'start_line: {start_line}; end_line: {end_line}')

    structure_log(data_dir, output_dir, log_name, log_format, start_line=start_line, end_line=end_line)

    print(f'window_size: {window_size}; step_size: {step_size}')

    train_ratio = args.train_ratio

    df = pd.read_csv(
        os.path.join(output_dir, f'{log_name}_structured.csv'),
        engine='c',
        na_filter=False,
        escapechar='\\',
        dtype=str,
    )

    print(len(df))

    # data preprocess
    df["Label"] = df["Label"].apply(lambda x: int(x != "-"))

    train_len = int(train_ratio * len(df))

    df_train = df[:train_len]
    df_test = df[train_len:].reset_index(drop=True)

    print('Start grouping.')

    # grouping with fixedSize window
    session_train_df = fixedSize_window(
        df_train[['Content', 'Label']],
        window_size=window_size, step_size=step_size
    )

    session_test_df = fixedSize_window(
        df_test[['Content', 'Label']],
        window_size=window_size, step_size=step_size
    )

    col = ['Content', 'Label', 'item_Label']
    spliter = ' ;-; '

    session_train_df = session_train_df[col].copy()
    session_train_df['session_length'] = session_train_df["Content"].apply(len)
    session_train_df["Content"] = session_train_df["Content"].apply(lambda x: spliter.join(x))

    mean_session_train_len = session_train_df['session_length'].mean()
    max_session_train_len = session_train_df['session_length'].max()
    num_anomalous_train = session_train_df['Label'].sum()
    num_normal_train = len(session_train_df['Label']) - session_train_df['Label'].sum()

    session_test_df = session_test_df[col].copy()
    session_test_df['session_length'] = session_test_df["Content"].apply(len)
    session_test_df["Content"] = session_test_df["Content"].apply(lambda x: spliter.join(x))

    mean_session_test_len = session_test_df['session_length'].mean()
    max_session_test_len = session_test_df['session_length'].max()
    num_anomalous_test = session_test_df['Label'].sum()
    num_normal_test = len(session_test_df['Label']) - session_test_df['Label'].sum()

    session_train_df.to_csv(os.path.join(output_dir, 'train.csv'), index=False)
    session_test_df.to_csv(os.path.join(output_dir, 'test.csv'), index=False)

    print('Train dataset info:')
    print(f"max session length: {max_session_train_len}; mean session length: {mean_session_train_len}\n")
    print(f"number of anomalous sessions: {num_anomalous_train}; number of normal sessions: {num_normal_train}; number of total sessions: {len(session_train_df['Label'])}\n")

    print('Test dataset info:')
    print(f"max session length: {max_session_test_len}; mean session length: {mean_session_test_len}\n")
    print(f"number of anomalous sessions: {num_anomalous_test}; number of normal sessions: {num_normal_test}; number of total sessions: {len(session_test_df['Label'])}\n")

    with open(os.path.join(output_dir, 'train_info.txt'), 'w') as file:
        file.write(f"max session length: {max_session_train_len}; mean session length: {mean_session_train_len}\n")
        file.write(f"number of anomalous sessions: {num_anomalous_train}; number of normal sessions: {num_normal_train}; number of total sessions: {len(session_train_df['Label'])}\n")

    with open(os.path.join(output_dir, 'test_info.txt'), 'w') as file:
        file.write(f"max session length: {max_session_test_len}; mean session length: {mean_session_test_len}\n")
        file.write(f"number of anomalous sessions: {num_anomalous_test}; number of normal sessions: {num_normal_test}; number of total sessions: {len(session_test_df['Label'])}\n")
