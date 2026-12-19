"""Evaluate geometric alignment and the visible-ink guard on a fixed protocol.

Run ``python test_guard_v2.py`` from the project environment. Defaults to V2
weights. For V1, pass ``--weights models/finger.pt --output results/v2/guard_v1``.
Clean renders and true masks are used only to score the two recovery paths.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import ImageDraw

import finger
import fixtures
from guard_v2 import guard
from networks import ROOT


SEEDS = range(620, 680)
WORD_SEED = 623
BODY_ROWS = tuple(range(91, 568, 34))


def test_identical_white_page_and_visible_wrong_page():
    clean, _ = fixtures.clean_page(620)
    other, _ = fixtures.clean_page(621)
    clean = np.where(clean < 150, 0, 255).astype(np.uint8)
    other = np.where(other < 150, 0, 255).astype(np.uint8)
    valid = np.full(clean.shape[:2], 255, np.uint8)
    unmasked = np.zeros_like(valid)
    assert guard(clean, clean, valid, unmasked, unmasked)
    assert not guard(clean, other, valid, unmasked, unmasked)


def test_insufficient_visible_ink():
    clean, _ = fixtures.clean_page(620)
    valid = np.full(clean.shape[:2], 255, np.uint8)
    unmasked = np.zeros_like(valid)
    blank = np.full_like(clean, 255)
    assert not guard(blank, blank, valid, unmasked, unmasked)
    assert not guard(clean, clean, unmasked, unmasked, unmasked)
    assert not guard(clean, clean, valid, valid, unmasked)


def fixed_fixture(seed, materials):
    return fixtures.fixture(seed, materials, with_glare=False)


def compare(page, reference, net):
    aligned = finger.align(reference, page)
    decisions = []

    def record_guard(*args):
        decision = guard(*args)
        decisions.append(decision)
        return decision

    # Use the identical warp for the V1 copy policy and the V2 guard.
    with patch.object(finger, 'align', return_value=aligned):
        baseline = finger.recover(page, net, reference, check=False)
        with patch.object(finger, 'guard', side_effect=record_guard):
            guarded = finger.recover(page, net, reference, check=True)
    if len(decisions) != int(aligned is not None):
        raise RuntimeError('The production guard should run exactly once after successful alignment.')
    return aligned is not None, any(decisions), baseline, guarded


def score(kind, seed, reference_seed, clean, reference_clean, page, reference, hand, net,
          word_y=None):
    aligned, accepted, baseline, guarded = compare(page, reference, net)
    covered = hand > 0
    changed = np.any(clean != reference_clean, axis=2)
    changed_hidden = changed & covered
    ink = covered & (clean.max(axis=2) < 130)
    row = dict(kind=kind, seed=seed, reference_seed=reference_seed, word_y=word_y, aligned=int(aligned),
               accepted=int(accepted), hand_pixels=int(covered.sum()),
               changed_pixels=int(changed.sum()), changed_hidden=int(changed_hidden.sum()))
    for name, data in [('baseline', baseline), ('guarded', guarded)]:
        used = data['used'] > 0
        row[f'{name}_copied'] = int(used.sum())
        row[f'{name}_hand_copied'] = int((used & covered).sum())
        row[f'{name}_changed_hidden_copied'] = int((used & changed_hidden).sum())
        row[f'{name}_hand_mae'] = float(np.abs(data['scan'][covered].astype(float) -
                                               clean[covered]).mean())
        row[f'{name}_ink_mae'] = (float(np.abs(data['scan'][ink].astype(float) -
                                              clean[ink]).mean()) if ink.any() else None)
        row[f'{name}_changed_hidden_mae_original'] = (
            float(np.abs(data['scan'][changed_hidden].astype(float) -
                         clean[changed_hidden]).mean()) if changed_hidden.any() else None)
        row[f'{name}_changed_hidden_mae_reference'] = (
            float(np.abs(data['scan'][changed_hidden].astype(float) -
                         reference_clean[changed_hidden]).mean()) if changed_hidden.any() else None)
    return row, baseline['scan'], guarded['scan']


def local_word_fixture(seed, materials, clean, y, replacement, preserve_tail=False):
    draw_text = ImageDraw.ImageDraw.text
    background = tuple(int(v) for v in clean[0, 0, ::-1])

    def replace_word(self, xy, text, *args, **kwargs):
        if xy == (30, y):
            first, space, tail = text.partition(' ')
            if preserve_tail:
                draw_text(self, xy, text, *args, **kwargs)
                font = kwargs['font']
                left, top, right, bottom = self.textbbox(xy, first, font=font)
                self.rectangle((left, top, right - 1, bottom), fill=background)
                text = replacement
            else:
                text = replacement + space + tail
        return draw_text(self, xy, text, *args, **kwargs)

    with patch.object(ImageDraw.ImageDraw, 'text', replace_word):
        return fixed_fixture(seed, materials)


def fully_hidden_word(materials):
    """Select the first printed word that can change without altering the primary image."""
    for seed in SEEDS:
        clean, _, page, reference, hand, _ = fixed_fixture(seed, materials)
        for y in BODY_ROWS:
            if np.count_nonzero(hand[y:y + 22, 30:88]) < 250:
                continue
            changed_clean, _, changed_page, changed_ref, _, _ = local_word_fixture(
                seed, materials, clean, y, 'VOID', preserve_tail=True
            )
            different = np.any(clean != changed_clean, axis=2)
            if (different.any() and np.all(hand[different] > 0) and
                    np.array_equal(page, changed_page) and not np.array_equal(reference, changed_ref)):
                return seed, y, clean, page, hand, changed_clean, changed_ref
    raise ValueError('No fully occluded word in the fixed test fixtures.')


def visible_word_y(seed, materials, clean, hand):
    """Place one word edit outside both synthetic capture occlusions."""
    ref_texture = materials[(seed + 11) % len(materials)]
    _, ref_hand, _ = fixtures.corrupt(clean, seed + 709, ref_texture, with_glare=False)
    occluded = (hand > 0) | (ref_hand > 0)
    start = (seed - SEEDS.start) % len(BODY_ROWS)
    for y in BODY_ROWS[start:] + BODY_ROWS[:start]:
        if not occluded[y - 10:y + 28, 20:100].any():
            return y
    raise ValueError(f'No visible candidate word for seed {seed}.')


def summarize(rows):
    n = len(rows)
    aligned = sum(row['aligned'] for row in rows)
    accepted = sum(row['accepted'] for row in rows)
    summary = dict(n=n, aligned=aligned, accepted=accepted,
                   alignment_rate=aligned / n, acceptance_rate=accepted / n,
                   acceptance_given_alignment=accepted / aligned if aligned else None,
                   changed_hidden=sum(row['changed_hidden'] for row in rows))
    for name in ('baseline', 'guarded'):
        summary[f'{name}_pairs_copying'] = sum(row[f'{name}_copied'] > 0 for row in rows)
        summary[f'{name}_changed_hidden_copied'] = sum(row[f'{name}_changed_hidden_copied']
                                                        for row in rows)
        summary[f'{name}_mean_hand_copy_ratio'] = float(np.mean([
            row[f'{name}_hand_copied'] / row['hand_pixels'] for row in rows
        ]))
        for suffix in ('hand_mae', 'ink_mae'):
            values = [row[f'{name}_{suffix}'] for row in rows if row[f'{name}_{suffix}'] is not None]
            summary[f'{name}_mean_{suffix}'] = float(np.mean(values)) if values else None
    return summary


def evaluate(weights, output):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    weights_bytes = weights.read_bytes()
    net = finger.FingerNet()
    net.load_state_dict(torch.load(io.BytesIO(weights_bytes), map_location='cpu', weights_only=True))
    net.eval()
    files = sorted((ROOT / 'data/fingertips').glob('*.png'))
    if len(files) != 134:
        raise ValueError('The fixed protocol requires all 134 original fingertip textures.')
    materials = files[67:]
    rows = []
    for seed in SEEDS:
        clean, _, page, reference, hand, _ = fixed_fixture(seed, materials)
        row, _, _ = score('same_page', seed, seed, clean, clean, page, reference, hand, net)
        rows.append(row)
        # Rotate to the next source page; preserve capture conditions within each pair.
        next_seed = SEEDS.start + (seed + 1 - SEEDS.start) % len(SEEDS)
        wrong_clean, wrong_text = fixtures.clean_page(next_seed)
        with patch.object(fixtures, 'clean_page', return_value=(wrong_clean, wrong_text)):
            _, _, _, wrong_ref, _, _ = fixed_fixture(seed, materials)
        row, _, _ = score('different_page', seed, next_seed, clean, wrong_clean, page, wrong_ref,
                          hand, net)
        rows.append(row)
        y = visible_word_y(seed, materials, clean, hand)
        changed_clean, _, _, changed_ref, _, _ = local_word_fixture(seed, materials, clean, y,
                                                                  'VOID', preserve_tail=True)
        row, _, _ = score('visible_word_challenge', seed, seed, clean, changed_clean, page,
                          changed_ref, hand, net, word_y=y)
        if not row['changed_pixels'] or row['changed_hidden']:
            raise ValueError(f'Expected a genuine word edit fully visible in the primary for {seed}.')
        rows.append(row)

    clean, _, page, _, hand, _ = fixed_fixture(WORD_SEED, materials)
    local_cases = []
    for kind, y, replacement, preserve_tail in [('partly_occluded_word', 125, 'Report', False),
                                                 ('visible_word', 295, 'Ledger', True)]:
        changed_clean, _, _, changed_ref, _, _ = local_word_fixture(WORD_SEED, materials, clean, y,
                                                                  replacement, preserve_tail)
        local_cases.append((kind, WORD_SEED, y, clean, page, hand, changed_clean, changed_ref))
    local_cases.append(('fully_occluded_word', *fully_hidden_word(materials)))
    panels = []
    for kind, seed, y, clean, page, hand, changed_clean, changed_ref in local_cases:
        row, baseline, guarded = score(kind, seed, seed, clean, changed_clean, page,
                                       changed_ref, hand, net, word_y=y)
        rows.append(row)
        crops = [image[y - 7:y + 27, 10:315] for image in
                 (clean, page, changed_ref, baseline, guarded)]
        panels.append(np.vstack(crops))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix('.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        model=weights.name,
        weights_sha256=hashlib.sha256(weights_bytes).hexdigest(),
        same_page=summarize([row for row in rows if row['kind'] == 'same_page']),
        different_page=summarize([row for row in rows if row['kind'] == 'different_page']),
        visible_word_challenge=summarize([row for row in rows if row['kind'] == 'visible_word_challenge']),
        local_word_edits=rows[-len(local_cases):],
        local_word_image_rows=['clean', 'primary', 'wrong_reference', 'baseline', 'guarded'],
        local_word_image_columns=[case[0] for case in local_cases],
    )
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    if not cv2.imwrite(str(output.with_name(output.name + '_word_edits.png')), np.hstack(panels)):
        raise OSError('Could not write local word-edit comparison image.')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=ROOT / 'models/finger_v2.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/v2/guard_v2')
    arguments = parser.parse_args()
    print(json.dumps(evaluate(arguments.weights, arguments.output), indent=2))
