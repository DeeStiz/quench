"""Split one fixed-token prompt into the rows consumed by each forward call."""


def prompt_chunks(ids, width, *, reserve_last=False):
    if len(ids) == 0 or width < 1:
        raise ValueError("expected tokens and a positive chunk width")
    stop = len(ids) - int(reserve_last)
    chunks = [ids[i:min(i + width, stop)] for i in range(0, stop, width)]
    if reserve_last:
        # mlx_lm BatchGenerator.insert_segments hands this token to GenerationBatch.
        chunks.append(ids[-1:])
    return chunks
