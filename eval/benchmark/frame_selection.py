"""Deterministic frame selection for benchmark sequences."""


def select_frame_positions(available_count, frame_cutoff, seq_length, *, context):
    """Select ordered positions; a None cutoff spans the full sequence, endpoints included."""
    if frame_cutoff is None:
        if seq_length <= 0:
            raise ValueError(f"{context}: seq_length must be positive")
        if available_count < seq_length:
            raise ValueError(
                f"{context}: scene has {available_count} available frames; "
                f"full-sequence sampling requires {seq_length}"
            )
        if seq_length == 1:
            return [0]
        return [
            (position * (available_count - 1)) // (seq_length - 1)
            for position in range(seq_length)
        ]
    if frame_cutoff <= 0:
        raise ValueError(f"{context}: num_views cutoff must be positive")
    if seq_length <= 0:
        raise ValueError(f"{context}: seq_length must be positive")
    if seq_length > frame_cutoff:
        raise ValueError(
            f"{context}: seq_length={seq_length} cannot exceed "
            f"num_views cutoff={frame_cutoff}"
        )
    if available_count < frame_cutoff:
        raise ValueError(
            f"{context}: scene has {available_count} available frames; "
            f"num_views cutoff requires {frame_cutoff}"
        )
    return [
        (position * frame_cutoff) // seq_length
        for position in range(seq_length)
    ]


def select_frames(candidates, frame_cutoff, seq_length, *, context):
    positions = select_frame_positions(
        len(candidates), frame_cutoff, seq_length, context=context
    )
    return [candidates[position] for position in positions]
