"""Prompt assignment and selection must preserve native SAM mask geometry."""
from collections import Counter

import numpy as np

from deadwoodai.learning.prompt_sam import foreground_point, proposal_windows, select_mask


def test_native_thin_mask_can_replace_a_wide_proposal_and_extend_beyond_it():
    proposal = np.zeros((40, 80), bool)
    proposal[12:29, 12:68] = True
    thin = np.zeros(proposal.shape, bool)
    thin[18:22, 8:72] = True  # SAM may recover endpoints beyond CNN.
    logits = np.where(np.stack([np.ones_like(thin), thin]), 5., -5.)
    before = logits.copy()
    selected, metrics = select_mask(logits, np.asarray([.99, .8]), proposal)
    assert selected == 1  # Reject a high-scoring background-sized mask.
    assert metrics["cnn_support"] > .8
    assert np.array_equal(logits, before)  # Selection never clips to the CNN mask.


def test_unstable_sam_candidates_are_unresolved():
    proposal = np.ones((10, 10), bool)
    logits = np.full((1, 10, 10), .1)
    assert select_mask(logits, np.asarray([.99]), proposal) is None


def test_log_shape_selection_avoids_compact_high_scoring_ground():
    proposal = np.zeros((50, 80), bool)
    proposal[10:40, 10:70] = True
    compact = np.zeros_like(proposal)
    compact[12:38, 12:68] = True
    thin = np.zeros_like(proposal)
    thin[22:26, 12:68] = True
    logits = np.where(np.stack([compact, thin]), 5., -5.)
    selected, _ = select_mask(logits, np.asarray([.95, .8]), proposal,
                               pixel_size=.1, min_elongation=6., max_width_m=2.5)
    assert selected == 1
    col, row = foreground_point(proposal, np.full(proposal.shape, .9))
    assert proposal[row, col] and 10 < row < 39 and 10 < col < 69


def test_each_eligible_proposal_gets_one_containing_tile():
    labels = np.zeros((512, 600), dtype="int32")
    labels[10:20, 10:100] = 1
    labels[210:260, 210:350] = 2
    labels[480:500, 560:590] = 3
    labels[80:100, 100:500] = 4  # Oversized.
    labels[70:72, 30:33] = 5  # Short.
    groups, audits = proposal_windows(labels, np.bincount(labels.ravel()), .1,
        tile_size=256, overlap=64, min_pixels=5, min_length_m=1., margin=4)
    assigned = Counter()
    for (col, row, width, height), items in groups:
        for item in items:
            assigned[item["proposal_id"]] += 1
            assert col <= item["col0"] < item["col1"] <= col+width
            assert row <= item["row0"] < item["row1"] <= row+height
    assert assigned == Counter({1: 1, 2: 1, 3: 1})
    assert {item["proposal_id"]: item["status"] for item in audits} == {
        4: "unresolved:proposal_exceeds_tile", 5: "unresolved:short_proposal"}
