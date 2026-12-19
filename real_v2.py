"""Evaluate finger segmentation on a fixed, independently rough-marked FairScan subset."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from statistics import mean, median
from zipfile import ZipFile

import cv2
import numpy as np
import torch

import finger
from scan import rectify


ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / 'real_annotations_v2.json'
DEMO_IDS = (167, 466, 490, 736, 825)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_sample(archive, entry):
    image_path = PurePosixPath(entry['image'])
    quad_path = image_path.parent.parent / 'quads' / image_path.with_suffix('.txt').name
    raw_bytes = archive.read(str(image_path))
    raw = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    corners = np.fromstring(archive.read(str(quad_path)).decode('ascii'), sep=' ').reshape(4, 2)
    height, width = raw.shape[:2]
    page = rectify(raw, corners * [width, height])
    height, width = page.shape[:2]
    truth = np.zeros((height, width), dtype=np.uint8)
    for polygon in entry['polygons']:
        points = np.asarray(polygon, dtype=float)
        pixels = np.rint(points * [(width - 1) / 1000, (height - 1) / 1000]).astype(np.int32)
        cv2.fillPoly(truth, [pixels], 255)
    is_positive = entry['status'] == 'positive'
    if is_positive != bool(np.any(truth)):
        raise ValueError(f'Annotation status and rasterized polygon disagree for {entry["id"]}')
    return raw_bytes, page, truth


def load_v2(path):
    net = finger.FingerNet()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.eval()


def score(truth, prediction):
    truth = truth > 0
    prediction = prediction > 0
    true_count = int(np.count_nonzero(truth))
    pred_count = int(np.count_nonzero(prediction))
    intersection = int(np.count_nonzero(truth & prediction))
    result = {'pred_pixels': pred_count, 'pred_fraction': pred_count / truth.size}
    if true_count == 0:
        return result
    result.update(
        iou=intersection / (true_count + pred_count - intersection),
        dice=2 * intersection / (true_count + pred_count),
        precision=intersection / pred_count if pred_count else 0.0,
        recall=intersection / true_count,
    )
    return result


def summarize(rows, names):
    positive = [row for row in rows if row['status'] == 'positive']
    negative = [row for row in rows if row['status'] == 'negative']
    methods = {}
    for name in names:
        metrics = {}
        for metric in ('iou', 'dice', 'precision', 'recall'):
            values = [row[f'{name}_{metric}'] for row in positive]
            metrics[metric] = {'mean': mean(values), 'median': median(values)}
        fractions = [row[f'{name}_pred_fraction'] for row in negative]
        methods[name] = {
            'positive_only': {
                'empty_prediction_count': sum(row[f'{name}_pred_pixels'] == 0 for row in positive),
                **metrics,
            },
            'negative_only': {
                'nonempty_prediction_count': sum(fraction > 0 for fraction in fractions),
                'predicted_page_fraction': {
                    'mean': mean(fractions),
                    'median': median(fractions),
                    'max': max(fractions),
                },
            },
        }
    return {
        'n': len(rows),
        'positive_n': len(positive),
        'negative_n': len(negative),
        'groups_n': len({row['group'] for row in rows}),
        'content_overlap_unclear_n': sum(row['content_overlap'] == 'unclear' for row in positive),
        'methods': methods,
    }


def write_image(path, image):
    # Encode to a byte stream so non-ASCII output directories work on all platforms.
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f'Cannot encode {path}')
    path.write_bytes(encoded.tobytes())


def panel(image, label, width=250, height=258):
    tile = np.full((height, width, 3), (244, 242, 238), dtype=np.uint8)
    scale = min((width - 16) / image.shape[1], (height - 39) / image.shape[0])
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rh, rw = resized.shape[:2]
    x, y = (width - rw) // 2, 30 + (height - 33 - rh) // 2
    tile[y:y + rh, x:x + rw] = resized
    cv2.putText(tile, label, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (33, 39, 46), 1, cv2.LINE_AA)
    return tile


def overlay(page, mask, color):
    color_image = np.full_like(page, color)
    tint = cv2.addWeighted(page, 0.37, color_image, 0.63, 0)
    return np.where((mask > 0)[:, :, None], tint, page)


def example_row(entry, page, truth, predictions):
    sample_id = entry['id']
    tiles = [
        panel(page, f'{sample_id} / Rectified image'),
        panel(overlay(page, truth, (211, 141, 5)), 'Rough reference'),
    ]
    labels = {'skin_rule': 'Skin rule', 'v1': 'V1', 'v2': 'V2'}
    for name, prediction in predictions.items():
        label = labels[name]
        if entry['status'] == 'positive':
            label += f' / IoU {score(truth, prediction)["iou"]:.3f}'
        else:
            label += f' / area {np.count_nonzero(prediction) / prediction.size:.2%}'
        tiles.append(panel(overlay(page, prediction, (36, 116, 248)), label))
    return cv2.hconcat(tiles)


def save_images(directory, entry, sample, predictions):
    raw_bytes, page, truth = sample
    sample_id = entry['id']
    (directory / f'{sample_id}_original.jpg').write_bytes(raw_bytes)
    write_image(directory / f'{sample_id}_rectified.png', page)
    write_image(directory / f'{sample_id}_rough_reference.png', truth)
    for name, prediction in predictions.items():
        write_image(directory / f'{sample_id}_{name}.png', prediction)
    comparison = example_row(entry, page, truth, predictions)
    write_image(directory / f'{sample_id}_comparison.png', with_attribution(comparison))
    return comparison


def with_attribution(comparison):
    attribution = np.full((49, comparison.shape[1], 3), (244, 242, 238), dtype=np.uint8)
    cv2.putText(attribution, 'FairScan v2.1 | pynicolas | CC BY-NC-SA 4.0', (9, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (33, 39, 46), 1, cv2.LINE_AA)
    cv2.putText(attribution, 'AI-assisted rough reference / unofficial annotations', (9, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (33, 39, 46), 1, cv2.LINE_AA)
    return cv2.vconcat([comparison, attribution])


def write_comparison(images_dir, comparisons, model_names):
    variant = 'v2' if 'v2' in model_names else 'baselines' if model_names else 'reference'
    montage = with_attribution(cv2.vconcat(comparisons))
    write_image(images_dir / f'fairscan_comparison_{variant}.png', montage)


def evaluate(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    annotations = json.loads(args.annotations.read_text(encoding='utf-8'))
    entries = annotations['samples']
    if len(entries) != 24 or len({entry['id'] for entry in entries}) != 24:
        raise ValueError('Expected the frozen 24-sample FairScan manifest.')
    nets = {}
    if not args.prepare_only:
        nets = {'skin_rule': None, 'v1': finger.load()}
        if not args.baselines_only:
            nets['v2'] = load_v2(args.v2_weights)
    if args.images_dir:
        args.images_dir.mkdir(parents=True, exist_ok=True)
        attribution = [
            f'{annotations["dataset"]} by {annotations["creator"]}',
            f'Source: {annotations["source"]}',
            f'License: {annotations["license"]} ({annotations["license_url"]})',
            'Changes: page rectification, AI-assisted rough finger annotation, and model overlays.',
        ]
        (args.images_dir / 'ATTRIBUTION.txt').write_text(
            '\n'.join(attribution) + '\n', encoding='utf-8'
        )
    requested_images = {entry['id'] for entry in entries} if args.all_images else set(DEMO_IDS)
    rows, comparisons = [], []
    with ZipFile(args.archive) as archive:
        for entry in entries:
            sample = read_sample(archive, entry)
            _, page, truth = sample
            predictions = {name: finger.mask(page, net) for name, net in nets.items()}
            height, width = truth.shape
            row = {field: entry[field] for field in ('id', 'image', 'group', 'status', 'content_overlap', 'note')}
            row.update(width=width, height=height, reference_pixels=int(np.count_nonzero(truth)))
            for name, prediction in predictions.items():
                row.update({f'{name}_{metric}': value for metric, value in score(truth, prediction).items()})
            rows.append(row)
            if args.images_dir and entry['id'] in requested_images:
                comparison = save_images(args.images_dir, entry, sample, predictions)
                if entry['id'] in DEMO_IDS:
                    comparisons.append(comparison)
    if comparisons:
        write_comparison(args.images_dir, comparisons, nets)
    if args.prepare_only:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = 'real_baselines' if args.baselines_only else 'real'
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (args.out / f'{prefix}_samples.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, nets)
    summary.update(
        dataset=annotations['dataset'],
        source=annotations['source'],
        creator=annotations['creator'],
        license=annotations['license'],
        annotation_method=annotations['annotation_method'],
        annotation_manifest_sha256=digest(args.annotations),
        model_weights_sha256={
            'v1': digest(ROOT / 'models/finger.pt'),
            **({'v2': digest(args.v2_weights)} if 'v2' in nets else {}),
        },
        rectification='Official FairScan quads and scan.rectify',
        models={'skin_rule': 'finger.mask with net=None', **{
            name: 'FingerNet / input 128x180 / sigmoid threshold 0.5' for name in nets if name != 'skin_rule'
        }},
        versions={'opencv': cv2.__version__, 'numpy': np.__version__, 'torch': torch.__version__},
    )
    (args.out / f'{prefix}_metrics.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Original FairScan v2.1 ZIP or the prepared 24-sample ZIP')
    parser.add_argument('--annotations', type=Path, default=ANNOTATIONS)
    parser.add_argument('--v2-weights', type=Path, default=ROOT / 'models/finger_v2.pt')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/v2')
    parser.add_argument('--images-dir', type=Path)
    parser.add_argument('--all-images', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Export rough references without loading model weights')
    mode.add_argument('--baselines-only', action='store_true', help='Score the skin rule and V1 while V2 weights are unavailable')
    args = parser.parse_args()
    if args.prepare_only and not args.images_dir:
        parser.error('--prepare-only requires --images-dir')
    if not (args.prepare_only or args.baselines_only or args.v2_weights.is_file()):
        parser.error(f'V2 weights do not exist at {args.v2_weights}; use --baselines-only to evaluate existing methods.')
    evaluate(args)


if __name__ == '__main__':
    main()
