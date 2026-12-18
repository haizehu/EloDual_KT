import numpy as np
from numba import njit

@njit
def _calculate_elo_core(flat_items, flat_ans, offsets, item_max, initial_rating, base_k, num_epochs, decay_rate):
    item_elos = np.ones(item_max + 1, dtype=np.float64) * initial_rating
    item_occurred = np.zeros(item_max + 1, dtype=np.bool_)
    item_attempts = np.zeros(item_max + 1, dtype=np.int64)

    for epoch in range(num_epochs):
        current_base_k = base_k * (decay_rate ** epoch)

        for s in range(len(offsets) - 1):
            start = offsets[s]
            end = offsets[s + 1]
            student_elo = initial_rating

            for idx in range(start, end):
                item = flat_items[idx]
                ans = flat_ans[idx]

                item_occurred[item] = True
                current_item_elo = item_elos[item]

                E_u = 1.0 / (1.0 + 10.0 ** ((current_item_elo - student_elo) / 400.0))
                S_u = float(ans)

                attempts = item_attempts[item]
                if attempts < 10:
                    dynamic_k = current_base_k * 4.0
                elif attempts < 30:
                    dynamic_k = current_base_k * 2.0
                else:
                    dynamic_k = current_base_k

                delta = dynamic_k * (S_u - E_u)
                student_elo += delta
                item_elos[item] -= delta
                item_attempts[item] += 1

    GD = np.full(item_max + 1, 0.5, dtype=np.float64)

    active_count = np.sum(item_occurred)
    min_elo = 0.0
    max_elo = 0.0
    elo_range = 0.0

    if active_count > 0:
        active_elos = item_elos[item_occurred]
        min_elo = active_elos.min()
        max_elo = active_elos.max()
        elo_range = max_elo - min_elo

        if max_elo > min_elo:
            GD = (item_elos - min_elo) / (max_elo - min_elo)
            GD[~item_occurred] = 0.5

    return GD, active_count, min_elo, max_elo, elo_range


def calculate_elo_difficulty(item_list, ans_list, item_max, initial_rating=1500, base_k=16, num_epochs=10, decay_rate=0.8):
    lengths = np.array([len(x) for x in item_list], dtype=np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)

    flat_items = np.concatenate([np.asarray(x, dtype=np.int64) for x in item_list])
    flat_ans = np.concatenate([np.asarray(x, dtype=np.int64) for x in ans_list])

    GD, active_count, min_elo, max_elo, elo_range = _calculate_elo_core(
        flat_items, flat_ans, offsets, item_max,
        float(initial_rating), float(base_k), int(num_epochs), float(decay_rate)
    )

    if active_count > 0 and elo_range > 0:
        print(f"Elo 极差诊断 -> 最低分: {min_elo:.0f}, 最高分: {max_elo:.0f}, 极差: {elo_range:.0f}")

    return GD