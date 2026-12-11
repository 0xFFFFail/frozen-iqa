"""frozen-iqa extract | fit | score"""
import argparse

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="frozen-iqa", description="Frozen SigLIP2 block features plus a closed-form kernel-ridge reader.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="cache block features of a folder of images (resumes if interrupted)")
    e.add_argument("--images", required=True, help="a folder (searched recursively) or a text file with one image path per line")
    e.add_argument("--out", required=True, help="feature file (.npz)")
    e.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    e.add_argument("--model-path", default=None, help=f"a local copy of {config.MODEL_ID} (default: download the pinned revision)")
    e.add_argument("--batch", type=int, default=config.BATCH)

    f = sub.add_parser("fit", help="fit the reader on labelled features")
    f.add_argument("--feats", required=True)
    f.add_argument("--labels", required=True, help="csv with an id column and a score column")
    f.add_argument("--out", required=True, help="model file (.npz)")
    f.add_argument("--id-col", default="id")
    f.add_argument("--score-col", default="score")
    f.add_argument("--group-col", default=None, help="keep rows of one group (e.g. a reference image) inside one inner-CV fold")
    f.add_argument("--where", default=None, help="fit only the label rows with COL=VALUE (e.g. set=training)")
    f.add_argument("--seed", type=int, default=config.SEED)

    s = sub.add_parser("score", help="score features with a fitted model")
    s.add_argument("--model", required=True)
    s.add_argument("--feats", required=True)
    s.add_argument("--out", required=True, help="csv (id,score)")

    a = ap.parse_args(argv)
    if a.cmd == "extract":
        from .encode import extract
        extract(a.images, a.out, device=a.device, model_path=a.model_path, batch=a.batch)
    elif a.cmd == "fit":
        from .pipeline import fit
        fit(a.feats, a.labels, a.out, a.id_col, a.score_col, a.group_col, a.where, seed=a.seed)
    else:
        from .pipeline import score
        ids, _ = score(a.model, a.feats, a.out)
        print(f"scored {len(ids)} images -> {a.out}")


if __name__ == "__main__":
    main()
