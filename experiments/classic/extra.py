"""Apply the exact frozen experiment to transfer archives, without updating them."""

from threadpoolctl import threadpool_limits

from experiment import HERE, aggregate, one, panel


if __name__ == "__main__":
    tag = "transfer"
    months = panel.periods(tag)
    directory = HERE / "work"
    directory.mkdir(exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for m in months:
            if not (directory / f"{tag}-{m}.npz").is_file():
                one(tag, m)
        aggregate(tag, months)
