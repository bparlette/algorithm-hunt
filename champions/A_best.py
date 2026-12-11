import math

def score(item, remaining, capacity):
    out = []
    num_items_in_bin = [1 + sum(1 for r in remaining if r == rc) for rc in remaining] if remaining else []
    for i, r in enumerate(remaining):
        if r - item > 0.15 * capacity:
            # Reward bins that can still fit the item with some remaining space and penalize bins with more items
            out.append(math.log(r - item + 1) / math.log(capacity) - 0.05 * (1 - r / capacity) - 0.02 * num_items_in_bin[i] / len(remaining))
        else:
            # Penalize bins that can only fit the item with very little remaining space
            out.append(1 - (r - item) / (0.15 * capacity) - 0.05 * (1 - r / capacity))
    return out
