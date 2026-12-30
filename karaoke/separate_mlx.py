"""Run the production RoFormer checkpoints with MLX on Apple GPUs.

Same weights, FP32 precision, windows, padding, gain and overlap-add as
benchmark_neural.py; only the inference framework differs.
"""

import argparse
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from benchmark_neural import ROOT, run_cases, sha
from stage_progress import progress_items, report_progress

PACKAGES = {'mlx-audio-separator': '0.1.20', 'mlx': '0.32.5'}
# Band layouts computed from the configuration, not trained weights.
COMPUTED = {'freq_indices', 'num_bands_per_freq', 'num_freqs_per_band'}


def load_config(path):
    import yaml

    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor('tag:yaml.org,2002:python/tuple',
                           lambda loader, node: tuple(loader.construct_sequence(node)))
    return yaml.load(Path(path).read_text(), Loader=Loader)


def check_weights(expected, loaded):
    """The package loads non-strictly; never separate with an untrained layer."""
    missing = expected.keys()-loaded.keys()-COMPUTED
    extra = loaded.keys()-expected.keys()
    mismatched = {key for key in expected.keys() & loaded.keys() if expected[key] != loaded[key]}
    if missing or extra or mismatched:
        raise ValueError(f'MLX model does not match the checkpoint: missing={sorted(missing)[:5]}, '
                         f'extra={sorted(extra)[:5]}, mismatched={sorted(mismatched)[:5]}')


def load_model(checkpoint, config):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_audio_separator.separator.models.roformer import loader

    weights = loader.convert_torch_to_mlx_weights(loader._load_state_dict(str(checkpoint)))
    loader._override_depth_from_weights(config, set(weights))
    create = (loader.create_mel_band_roformer_mlx if 'num_bands' in config['model'] else
              loader.create_bs_roformer_mlx)
    model = create(config)
    if 'final_norm.weight' not in weights:
        # The package always normalizes here; this checkpoint's architecture does not.
        model.final_norm = nn.Identity()
    check_weights({key: value.shape for key, value in tree_flatten(model.parameters())},
                  {key: value.shape for key, value in weights.items()})
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    mx.eval(model.parameters())
    return model


def separate(predict, x, chunk):
    """Match the pinned runner's reflection, 50% windows and addition order."""
    from scipy.signal.windows import hamming
    gain = min(1., .7/max(float(np.max(np.abs(x))), 1e-8))
    step = pad = chunk//2
    audio = np.pad((x*gain).T, ((0, 0), (pad, pad)), mode='reflect').astype('float32')
    window = hamming(chunk).astype('float32')
    result, counter = np.zeros_like(audio), np.zeros_like(audio)
    previous, output = None, None
    for start in progress_items([min(i, audio.shape[-1]-chunk) for i in range(0, audio.shape[-1], step)]):
        if start != previous:  # The final window can repeat; its prediction is the same.
            output, previous = predict(audio[:, start:start+chunk]), start
            if output.shape != (len(audio), chunk):
                raise ValueError('Unexpected single-target RoFormer output shape')
        result[:, start:start+chunk] += output*window
        counter[:, start:start+chunk] += window
    return (result/np.maximum(counter, 1e-10)).T[pad:pad+len(x)]/gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--target-stem', default='vocals')
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-only', action='store_true', help='Skip the unused complementary output')
    args = parser.parse_args()
    installed = {name: version(name) for name in PACKAGES}
    if installed != PACKAGES:
        raise ValueError(f'Inspected MLX packages required: {PACKAGES}; installed: {installed}')
    import mlx.core as mx
    report_progress(detail='加载模型')
    started = time.perf_counter()
    checkpoint, config = ROOT/'models/pretrained'/args.model, load_config(args.config)
    if config['training']['target_instrument'] != args.target_stem:
        raise ValueError('Requested stem differs from the single trained target')
    model = load_model(checkpoint, config)
    chunk = int(config['model']['stft_hop_length'])*(int(config['inference']['dim_t'])-1)
    load_seconds = time.perf_counter()-started

    def predict(samples):
        output = model(mx.array(samples[None]))
        mx.eval(output)
        return np.array(output).reshape(-1, output.shape[-1])

    def infer(x):
        vocals = separate(predict, x, chunk)
        return (None if args.target_only else x-vocals), vocals
    run_cases(infer, args.output, dict(model=args.model, target_stem=args.target_stem, model_sha256=sha(checkpoint),
        config=dict(path=str(args.config), sha256=sha(args.config)), device='mlx', packages=installed,
        load_seconds_excluding_imports=load_seconds, chunk_samples=chunk, hop_samples=chunk//2,
        input_gain='min(1, 0.7 / peak); restored', runner_sha256=sha(__file__)),
        args.inputs, target_only=args.target_only)


if __name__ == '__main__':
    main()
