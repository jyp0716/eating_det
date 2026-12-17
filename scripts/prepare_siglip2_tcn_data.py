"""Select and verify Ego4D sources for the SigLIP2 TCN pipeline."""
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from uuid import UUID

import ijson
import numpy as np

from siglip2_tcn_reproduce import labels, narration, narration_items, write_json


def read_uids(path):
    if path.suffix == ".json":
        values = [v["video_uid"] for v in json.loads(path.read_text())["videos"]]
    else:
        values = path.read_text().split()
    return {str(UUID(uid)) for uid in values}


def availability(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        first = handle.readline()
        if not first.startswith("#"):
            handle.seek(0)
        holdings = {}
        for row in csv.DictReader(handle):
            if row["part"] != "video_540ss" or not row["uid"] or not row["path"].endswith(".mp4"):
                continue
            uid = str(UUID(row["uid"]))
            size = int(row["size"] or 0)
            if size > 0:
                if uid in holdings:
                    raise ValueError(f"Multiple 540ss assets for {uid}; choose a pinned asset manifest.")
                holdings[uid] = row
    if not holdings:
        raise ValueError("Manifest has no video_540ss MP4 assets.")
    return holdings


def read_metadata(path):
    if path.name.endswith(".part"):
        raise ValueError("Use a complete Ego4D metadata JSON.")
    with path.open("rb") as handle:
        data = {}
        for video in ijson.items(handle, "videos.item"):
            data[video["video_uid"]] = {
                "university": video.get("university") or video.get("video_source"),
                "participant": video.get("fb_participant_id") or video.get("participant_id"),
                "duration": float(video.get("duration_sec") or 0),
                "split_em": video.get("split_em"),
                "scenarios": video.get("scenarios") or [],
            }
    return data


def positive_seconds(path, assets):
    result = {}
    for uid, video in narration_items(path):
        if uid in assets:
            spans = labels(narration(video))["positive"]
            result[uid] = sum(b-a for a,b in spans)
    return result


def density_pool(assets, seconds, metadata, budget_gb, negative_count, reserved):
    cap = budget_gb * 1e9
    ranked = sorted((uid for uid in seconds if seconds[uid] > 0 and uid in metadata),
                    key=lambda uid: (-seconds[uid] / int(assets[uid]["size"]), uid))
    selected = set()
    used = 0
    for uid in ranked:
        size = int(assets[uid]["size"])
        if used + size <= cap:
            selected.add(uid)
            used += size
    # Screen out food-related scenarios and require an available narration pass.
    food_words = ("eat","food","drink","meal","cook","kitchen","snack","餐","食","烹")
    negative = []
    for uid in sorted(assets.keys() & metadata.keys() & seconds.keys()):
        scenarios = metadata[uid]["scenarios"]
        if uid in reserved or seconds[uid] or not scenarios:
            continue
        name = " ".join(map(str, scenarios)).lower()
        if not any(word in name for word in food_words):
            negative.append(uid)
    rng = np.random.RandomState(0)
    rng.shuffle(negative)
    return selected | set(negative[:negative_count]) | reserved


def group_split(uids, metadata, seconds, mq_holdout):
    blocked_groups = {group_key(metadata[uid]) for uid in mq_holdout & metadata.keys()}
    blocked_groups.discard(None)
    groups = defaultdict(list)
    excluded = defaultdict(list)
    for uid in sorted(uids):
        group = group_key(metadata.get(uid, {}))
        if uid in mq_holdout or group in blocked_groups or group is None:
            reason = "mq_source" if uid in mq_holdout else (
                "mq_participant" if group in blocked_groups else "missing_participant")
            excluded[reason].append(uid)
        else:
            groups[group].append(uid)
    if len(groups) < 3:
        raise ValueError("At least three eligible participant groups are required for grouped training.")
    rng = np.random.RandomState(0)
    order = sorted(groups)
    rng.shuffle(order)
    mass = {key: sum(seconds.get(uid, 0.) for uid in group) for key, group in groups.items()}
    order.sort(key=mass.get, reverse=True)
    parts = ("train","val","test")
    if sum(mass[key]>0 for key in order) < len(parts):
        raise ValueError("Each grouped split needs at least one participant with positive narration.")
    target = dict(zip(parts, np.array([.7,.15,.15])*sum(mass.values())))
    quotas = dict(zip(parts, np.array([.7,.15,.15])*sum(map(len, groups.values()))))
    assigned = dict.fromkeys(parts, 0.0)
    video_counts = dict.fromkeys(parts, 0)
    result = []
    for index,key in enumerate(order):
        if index < len(parts):
            split = parts[index]
        elif mass[key] > 0:
            split = max(parts, key=lambda p: target[p]-assigned[p])
        else:
            split = max(parts, key=lambda p: quotas[p]-video_counts[p])
        assigned[split] += mass[key]
        video_counts[split] += len(groups[key])
        result += [{"video_uid":uid,"split":split,"university":key[0],"participant":key[1]}
                   for uid in groups[key]]
    return result, dict(excluded), assigned


def group_key(entry):
    university, participant = entry.get("university"), entry.get("participant")
    if university is not None and participant is not None and str(university).strip() and str(participant).strip():
        return str(university), str(participant)
    return None


def plan(args, assets):
    metadata = read_metadata(args.metadata)
    seconds = positive_seconds(args.narration, assets)
    val, test = read_uids(args.mq_val), read_uids(args.mq_test)
    if not val or not test:
        raise ValueError("Both primary MQ holdout lists must be nonempty.")
    if (val | test) - metadata.keys():
        raise ValueError("MQ holdout source IDs are missing from the complete metadata.")
    if args.uids_all:
        uids = read_uids(args.uids_all) | read_uids(args.uids_mq)
        selection = "provided_uid_lists"
    else:
        uids = density_pool(assets, seconds, metadata, args.budget_gb, args.easy_negatives,
                            read_uids(args.uids_mq))
        selection = "density_reconstruction"
    missing = uids - assets.keys()
    if missing:
        raise ValueError(f"{len(missing)} requested UIDs have no authorized 540ss asset.")
    result, excluded, seconds_by_split = group_split(uids, metadata, seconds, val | test)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"download_uids.txt").write_text("".join(f"{uid}\n" for uid in sorted(uids)))
    with (args.output/"grouped_split.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=("video_uid","split","university","participant"))
        writer.writeheader()
        writer.writerows(result)
    for name, items in (("mq_val_uids",val),("mq_test_uids",test)):
        (args.output/f"{name}.txt").write_text("".join(f"{uid}\n" for uid in sorted(items)))
    write_json(args.output/"data_audit.json", {
        "selection": selection, "download_count":len(uids),
        "expected_bytes":sum(int(assets[uid]["size"]) for uid in uids),
        "groups_by_split": {split:len({(row["university"],row["participant"]) for row in result if row["split"]==split})
                            for split in ("train","val","test")},
        "positive_narration_seconds":seconds_by_split, "excluded":excluded,
    })


def verify(raw, uids, assets, verify_hash):
    issues = {}
    for uid in sorted(uids):
        path = raw / f"{uid}.mp4"
        if uid not in assets:
            issues[uid] = "missing_manifest_entry"
        elif not path.is_file():
            issues[uid] = "missing"
        elif path.stat().st_size != int(assets[uid]["size"]):
            issues[uid] = "size_mismatch"
        elif verify_hash:
            md5 = assets[uid].get("md5", "")
            if len(md5) != 32:
                continue
            hash_value = hashlib.md5()
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024*1024), b""):
                    hash_value.update(block)
            if md5.lower() != hash_value.hexdigest():
                issues[uid] = "md5_mismatch"
    print(json.dumps({"requested":len(uids),"valid":len(uids)-len(issues),"issues":issues},indent=2))
    return not issues


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    design=commands.add_parser("plan")
    design.add_argument("--manifest",type=Path,required=True)
    design.add_argument("--metadata",type=Path,required=True)
    design.add_argument("--narration",type=Path,required=True)
    design.add_argument("--mq-val",type=Path,required=True)
    design.add_argument("--mq-test",type=Path,required=True)
    design.add_argument("--uids-all",type=Path)
    design.add_argument("--uids-mq",type=Path,required=True)
    design.add_argument("--budget-gb",type=float,default=200)
    design.add_argument("--easy-negatives",type=int,default=105)
    design.add_argument("--output",type=Path,required=True)
    check=commands.add_parser("verify")
    check.add_argument("--manifest",type=Path,required=True)
    check.add_argument("--raw",type=Path,required=True)
    check.add_argument("--uids",type=Path,required=True)
    check.add_argument("--md5",action="store_true")
    download=commands.add_parser("download")
    download.add_argument("--lab22",default="lab22")
    download.add_argument("--output",type=Path,required=True)
    download.add_argument("--uids",type=Path)
    args=parser.parse_args()
    if args.action=="download":
        if args.uids and not read_uids(args.uids):
            parser.error("Video UID list is empty.")
        options=(["--parts","video_540ss","--uid-file",str(args.uids),"--no-metadata"]
                 if args.uids else ["--parts","annotations","--metadata"])
        subprocess.run([args.lab22,"download","ego4d","-o",str(args.output),*options,"-y"],check=True)
    elif args.action=="verify":
        raise SystemExit(0 if verify(args.raw, read_uids(args.uids), availability(args.manifest),args.md5) else 1)
    else:
        if not 0 < args.budget_gb < float("inf") or args.easy_negatives<0:
            parser.error("Invalid selection budgets.")
        plan(args, availability(args.manifest))


if __name__=="__main__":
    main()
