#!/usr/bin/env python3
"""
Stage 1 Additional Real Public Data Fetch — Study
1. IMGT/HLA protein alignments (A_prot.txt, B_prot.txt, C_prot.txt) for exact Grantham HED
2. Zenodo 18445440 data_cna.txt + data_facets_arm_level.txt (6p arm-level vs focal HLA-I LOH & 6p21 calibration)
3. MSK-CHORD additional timelines (specimen sequencing date for exact left-truncation, ECOG PS, tumor sites, progression)
4. Complete PATIENT+SAMPLE clinical tables (incl. OS_MONTHS/OS_STATUS) for non-MSK cohorts (skcm_dfci_2015, mel_ucla_2016, mel_dfci_2019, lung_nci_2022)
5. TCGA PanCanAtlas 2018 Open-Tier 32-cancer clinical OS + GISTIC2 6p21.32 (HLA-A, HLA-B, HLA-C, B2M) CNA (ZERO controlled GDC files!)
"""
import gzip
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ResearchPipeline/1.0"}


def download_file(url: str, dest: Path, timeout: int = 300):
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as out:
            while True:
                c = r.read(1024 * 256)
                if not c:
                    break
                out.write(c)


def fetch_json(url: str, data=None, timeout: int = 90):
    headers = dict(UA)
    if data is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1024 * 256), b""):
            h.update(c)
    return h.hexdigest()


def save_cbio_full_clinical(study_id: str, dest: Path):
    rows_p = fetch_json(f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType=PATIENT&pageSize=200000")
    rows_s = fetch_json(f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType=SAMPLE&pageSize=200000")
    pt = {}
    for r in rows_p:
        pt.setdefault(r["patientId"], {})[r["clinicalAttributeId"]] = r["value"]
    by_s = {}
    for r in rows_s:
        rec = by_s.setdefault(r["sampleId"], {"patientId": r["patientId"], "sampleId": r["sampleId"]})
        rec[r["clinicalAttributeId"]] = r["value"]
    merged = [{**pt.get(v["patientId"], {}), **v} for v in by_s.values()]
    df = pd.DataFrame(merged)
    df.to_csv(dest, sep="\t", index=False)
    return len(df)


def fetch_tcga_pancan_6p21_and_os(dest_gz: Path):
    """Fetch open-tier TCGA PanCanAtlas 2018 clinical OS + GISTIC2 CNA for HLA-A (3105), HLA-B (3106), HLA-C (3107), B2M (567) concurrently."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if dest_gz.exists() and dest_gz.stat().st_size > 100000:
        df = pd.read_csv(dest_gz, sep="\t", low_memory=False)
        return len(df)
    studies = json.loads((VAL_DIR / "tcga_pancan_open_tier_studies.json").read_text(encoding="utf-8"))
    entrez_ids = [3105, 3106, 3107, 567]
    entrez_map = {3105: "CNA_HLA_A", 3106: "CNA_HLA_B", 3107: "CNA_HLA_C", 567: "CNA_B2M"}

    def pull_one(st):
        sid = st["studyId"]
        cancer = sid.replace("_tcga_pan_can_atlas_2018", "").upper()
        p_rows = fetch_json(f"https://www.cbioportal.org/api/studies/{sid}/clinical-data?clinicalDataType=PATIENT&pageSize=100000", timeout=25)
        s_rows = fetch_json(f"https://www.cbioportal.org/api/studies/{sid}/clinical-data?clinicalDataType=SAMPLE&pageSize=100000", timeout=25)
        pt = {}
        for r in p_rows:
            a = r["clinicalAttributeId"]
            if a in ("OS_MONTHS", "OS_STATUS", "AGE", "SEX", "AJCC_PATHOLOGIC_TUMOR_STAGE", "PFS_MONTHS", "PFS_STATUS"):
                pt.setdefault(r["patientId"], {})[a] = r["value"]
        samp = {}
        for r in s_rows:
            a = r["clinicalAttributeId"]
            rec = samp.setdefault(r["sampleId"], {"patientId": r["patientId"], "sampleId": r["sampleId"]})
            if a in ("TMB_NONSYNONYMOUS", "ANEUPLOIDY_SCORE", "MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE", "CANCER_TYPE"):
                rec[a] = r["value"]
        cna_map = {}
        sample_ids = list(samp.keys())
        if sample_ids:
            try:
                cna_data = fetch_json(
                    f"https://www.cbioportal.org/api/molecular-profiles/{sid}_gistic/discrete-copy-number/fetch?discreteCopyNumberEventType=ALL",
                    data={"sampleIds": sample_ids, "entrezGeneIds": entrez_ids},
                    timeout=35,
                )
                for item in cna_data:
                    gname = entrez_map.get(item.get("entrezGeneId"))
                    if gname:
                        cna_map.setdefault(item["sampleId"], {})[gname] = item.get("alteration")
            except Exception:
                pass
        return [{"TCGA_STUDY": cancer, "studyId": sid, **pt.get(srec["patientId"], {}), **srec, **cna_map.get(smp_id, {})} for smp_id, srec in samp.items()]

    all_rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(pull_one, st): st["studyId"] for st in studies}
        for fut in as_completed(futs):
            try:
                res = fut.result()
                all_rows.extend(res)
            except Exception as e:
                print(f"  TCGA warn {futs[fut]}: {e}")
    df = pd.DataFrame(all_rows)
    df.to_csv(dest_gz, sep="\t", index=False, compression="gzip")
    return len(df)


def main():
    t0 = time.time()
    new_entries = []

    # 1. IMGT/HLA protein alignments (A, B, C)
    imgt_base = "https://raw.githubusercontent.com/ANHIG/IMGTHLA/Latest/alignments"
    for locus in ("A", "B", "C"):
        u = f"{imgt_base}/{locus}_prot.txt"
        dest = VAL_DIR / f"imgt_hla_{locus}_prot.txt"
        download_file(u, dest)
        new_entries.append((dest, u, f"IMGT/HLA Latest canonical HLA-{locus} protein alignment for exact Grantham HED calculation"))

    # 2. Zenodo 18445440 data_cna.txt + data_facets_arm_level.txt (focal vs 6p arm-level LOH & 6p21 CNA calibration)
    zen = "https://zenodo.org/api/records/18445440/files"
    for fn, role in [
        ("data_cna.txt", "Primary Layer A (6p21 Calibration): MSK-50K gene-level CNA for 6p21.32-vs-LOHHLA concordance calibration"),
        ("data_facets_arm_level.txt", "Primary Layer A (Focal vs 6p Arm LOH): MSK-50K FACETS chromosome-arm copy-number/LOH calls"),
    ]:
        u = f"{zen}/{fn}/content"
        dest = PRI_DIR / f"msk50k_{fn}"
        download_file(u, dest, timeout=480)
        new_entries.append((dest, u, role))

    # 3. MSK-CHORD additional timelines (specimen sequencing date, ECOG PS, diagnosis, tumor sites, progression)
    dh = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/msk_chord_2024"
    for fn, role in [
        ("data_timeline_specimen.txt", "Primary Layer B (Left-Truncation): MSK-CHORD specimen/sequencing timestamp timeline"),
        ("data_timeline_performance_status.txt", "Primary Layer B (Confounder): MSK-CHORD longitudinal ECOG performance status"),
        ("data_timeline_tumor_sites.txt", "Primary Layer B (Confounder): MSK-CHORD baseline liver/brain/bone metastasis timelines"),
        ("data_timeline_progression.txt", "Primary Layer B (Secondary Endpoint): MSK-CHORD longitudinal progression timelines (rwPFS)"),
    ]:
        u = f"{dh}/{fn}"
        dest = PRI_DIR / f"msk_chord_{fn}"
        download_file(u, dest, timeout=240)
        new_entries.append((dest, u, role))

    # 4. Complete PATIENT+SAMPLE clinical tables for non-MSK external cohorts (overwriting sample-only TSVs)
    for sid, role in [
        ("skcm_dfci_2015", "Validation 2b (Full Patient+Sample): DFCI Melanoma 4-digit germline HLA-A/B/C + OS/PFS"),
        ("mel_ucla_2016", "Validation 2c (Full Patient+Sample): UCLA Melanoma 4-digit germline HLA-A/B/C + OS"),
        ("mel_dfci_2019", "Validation 3b (Full Patient+Sample): DFCI Melanoma OS/PFS/PURITY paired with Liu 2019 LOH"),
        ("lung_nci_2022", "Validation 3c (Full Patient+Sample): NCI Sherlock-Lung non-ICI baseline HLA_LOH + OS"),
    ]:
        dest = VAL_DIR / f"{sid}_clinical.tsv"
        nrows = save_cbio_full_clinical(sid, dest)
        print(f"  Refreshed {sid}: {nrows} rows")
        new_entries.append((dest, f"https://www.cbioportal.org/api/studies/{sid}/clinical-data", role))

    # 5. TCGA PanCanAtlas Open-Tier 6p21.32 CNA + OS (32 cancers, ZERO controlled GDC files)
    tcga_dest = VAL_DIR / "tcga_pancan_open_6p21_os.tsv.gz"
    n_tcga = fetch_tcga_pancan_6p21_and_os(tcga_dest)
    print(f"  TCGA PanCanAtlas Open-Tier 6p21+OS: {n_tcga} rows")
    new_entries.append((tcga_dest, "https://www.cbioportal.org/api/molecular-profiles/gistic", "Validation 4 (Pre-ICI Pan-Cancer Baseline): TCGA PanCanAtlas 2018 Open-Tier 32-cancer GISTIC2 6p21.32 (HLA-A/B/C/B2M) CNA + OS (ZERO controlled GDC files)"))

    # Update DATA_MANIFEST.json & SHA256SUMS.txt seamlessly
    man_path = RAW_DIR / "DATA_MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    by_rel = {f["rel_path"]: f for f in man["files"]}
    for dest, url, role in new_entries:
        rel = str(dest.relative_to(RAW_DIR))
        by_rel[rel] = {
            "rel_path": rel,
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "role": role,
        }
    files_sorted = [by_rel[k] for k in sorted(by_rel.keys())]
    tot_b = sum(f["bytes"] for f in files_sorted)
    man["files"] = files_sorted
    man["file_count"] = len(files_sorted)
    man["total_bytes"] = tot_b
    man["total_mb"] = round(tot_b / 1e6, 2)
    man["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    man_path.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(f"{f['sha256']}  {f['rel_path']}" for f in files_sorted) + "\n", encoding="utf-8")

    # Quick print of schemas for Stage-1 modeling
    for rel in [
        "primary/msk_chord_data_timeline_specimen.txt",
        "primary/msk_chord_data_timeline_performance_status.txt",
        "primary/msk_chord_data_timeline_tumor_sites.txt",
        "primary/msk_chord_data_timeline_progression.txt",
        "primary/msk50k_data_facets_arm_level.txt",
        "validation/skcm_dfci_2015_clinical.tsv",
        "validation/mel_ucla_2016_clinical.tsv",
        "validation/mel_dfci_2019_clinical.tsv",
        "validation/lung_nci_2022_clinical.tsv",
        "validation/tcga_pancan_open_6p21_os.tsv.gz",
    ]:
        df = pd.read_csv(RAW_DIR / rel, sep="\t", comment="#", nrows=3, low_memory=False)
        print(f"SCHEMA {rel}: {list(df.columns)[:16]}")

    print(f"DONE Stage-1 additional fetch in {time.time()-t0:.1f}s: {man['file_count']} total files, {man['total_mb']} MB")


if __name__ == "__main__":
    main()
