import os
import re
from collections import defaultdict, deque

import nibabel as nib
import pandas as pd
import torch
from torch.utils.data import Dataset


def check_id(id_ga, id_fa, g_path, w_path):
    g_dir_baseline = os.path.join(g_path, id_ga, "Baseline")
    g_dir_two_year = os.path.join(g_path, id_ga, "Twoyear")
    w_dir_baseline = os.path.join(
        w_path, id_fa, "ses-00A", "dti", "dti_FA"
    )
    w_dir_two_year = os.path.join(
        w_path, id_fa, "ses-02A", "dti", "dti_FA"
    )

    if not (
        os.path.exists(g_dir_baseline)
        and os.path.exists(g_dir_two_year)
        and os.path.exists(w_dir_baseline)
        and os.path.exists(w_dir_two_year)
    ):
        return False

    anat_dir_path_baseline = next(
        (
            os.path.join(g_dir_baseline, subdir)
            for subdir in os.listdir(g_dir_baseline)
            if subdir.startswith("anat_201")
            and os.path.isdir(os.path.join(g_dir_baseline, subdir))
        ),
        None,
    ) or next(
        (
            os.path.join(g_dir_baseline, subdir)
            for subdir in os.listdir(g_dir_baseline)
            if subdir.startswith("anat_NORM")
            and os.path.isdir(os.path.join(g_dir_baseline, subdir))
        ),
        None,
    )

    anat_dir_path_two_year = next(
        (
            os.path.join(g_dir_two_year, subdir)
            for subdir in os.listdir(g_dir_two_year)
            if subdir.startswith("anat_201")
            and os.path.isdir(os.path.join(g_dir_two_year, subdir))
        ),
        None,
    ) or next(
        (
            os.path.join(g_dir_two_year, subdir)
            for subdir in os.listdir(g_dir_two_year)
            if subdir.startswith("anat_NORM")
            and os.path.isdir(os.path.join(g_dir_two_year, subdir))
        ),
        None,
    )

    if not (anat_dir_path_baseline and anat_dir_path_two_year):
        return False

    required_files = [
        os.path.join(anat_dir_path_baseline, "smwc1pT1.nii"),
        os.path.join(anat_dir_path_two_year, "smwc1pT1.nii"),
        os.path.join(w_dir_baseline, "tbdti32ch_FA.nii.gz"),
        os.path.join(w_dir_two_year, "tbdti32ch_FA.nii.gz"),
    ]

    return all(os.path.exists(file_path) for file_path in required_files)


def process_data(g_path, w_path):
    g_list = os.listdir(g_path)
    w_list = os.listdir(w_path)

    gray_paths_baseline = []
    white_paths_baseline = []
    gray_paths_two_year = []
    white_paths_two_year = []

    attention = pd.read_csv(
        ".../twoyear.csv"
    ).iloc[:, 1:]

    cognition = pd.read_csv(
        ".../twoyear.csv"
    ).iloc[:, 1:]

    fmri_baseline = pd.read_csv(
        ".../sfnc_baseline.csv"
    ).iloc[:, 1:]

    fmri_twoyear = pd.read_csv(
        ".../sfnc_twoyear.csv"
    ).iloc[:, 1:]

    def suffix8(value):
        match = re.search(r"([A-Za-z0-9]{8})$", str(value))
        return match.group(1).upper() if match else None

    def align_common_ids(gray_ids, white_ids):
        white_ids_by_suffix = defaultdict(deque)

        for white_id in white_ids:
            suffix = suffix8(white_id)
            if suffix:
                white_ids_by_suffix[suffix].append(white_id)

        common_ids = []
        gray_ids_common = []
        white_ids_common = []

        for gray_id in gray_ids:
            suffix = suffix8(gray_id)

            if suffix and white_ids_by_suffix[suffix]:
                white_id = white_ids_by_suffix[suffix].popleft()
                common_ids.append(gray_id)
                gray_ids_common.append(gray_id)
                white_ids_common.append(white_id)

        for gray_id, white_id in zip(gray_ids_common, white_ids_common):
            assert suffix8(gray_id) == suffix8(
                white_id
            ), f"Mismatch: {gray_id} vs {white_id}"

        aligned_ids = pd.DataFrame(
            {
                "common_ids": common_ids,
                "g_list_common": gray_ids_common,
                "w_list_common": white_ids_common,
            }
        )

        return (
            aligned_ids,
            common_ids,
            gray_ids_common,
            white_ids_common,
        )

    (
        df_aligned,
        common_ids,
        g_list_common,
        w_list_common,
    ) = align_common_ids(g_list, w_list)

    pairs = [
        (gray_id, white_id)
        for gray_id, white_id in zip(g_list_common, w_list_common)
        if check_id(gray_id, white_id, g_path, w_path)
    ]

    if pairs:
        valid_ids, valid_ids_fa = map(list, zip(*pairs))
    else:
        valid_ids, valid_ids_fa = [], []

    def convert_idspace_by_last8(
        dataframe,
        id_col,
        target_ids,
        keep_original=False,
    ):
        if id_col not in dataframe.columns:
            raise KeyError(
                f"'{id_col}' not found in dataframe columns: "
                f"{list(dataframe.columns)}"
            )

        if not target_ids:
            return dataframe.iloc[0:0].copy()

        map_df = pd.DataFrame({"w_id": target_ids})
        map_df["s8"] = map_df["w_id"].map(suffix8)
        map_df = map_df.drop_duplicates(subset="s8", keep="first")

        output = dataframe.copy()
        output["s8"] = output[id_col].map(suffix8)
        output = output.merge(
            map_df[["s8", "w_id"]],
            on="s8",
            how="inner",
        )

        if keep_original:
            output = output.rename(columns={id_col: "g_id"})
            output = output.rename(columns={"w_id": id_col})
        else:
            output[id_col] = output["w_id"]
            output = output.drop(columns=["w_id"])

        output = output.drop(columns=["s8"])
        return output

    df_valid_id = pd.DataFrame(valid_ids, columns=["ID"])
    df_valid_merge_cognition = df_valid_id.merge(
        cognition,
        on="ID",
        how="inner",
    )
    df_valid_merge_cognition_attn = df_valid_merge_cognition.merge(
        attention,
        on="ID",
        how="inner",
    )

    all_merge = (
        df_valid_merge_cognition_attn.merge(
            fmri_baseline,
            on="ID",
            how="inner",
        )
        .merge(
            fmri_twoyear,
            on="ID",
            how="inner",
        )
    )

    all_merge_fa = convert_idspace_by_last8(
        all_merge,
        id_col="ID",
        target_ids=valid_ids_fa,
        keep_original=False,
    )

    valid_id_merge_fa = all_merge_fa["ID"].tolist()
    valid_id_merge = all_merge["ID"].tolist()

    cognition_values = all_merge.iloc[:, 1]
    attention_values = all_merge.iloc[:, 2]

    list_cognition_values_truncated = [
        int(value * 10000) / 10000
        for value in cognition_values
    ]
    list_attention_values_truncated = [
        int(value * 10000) / 10000
        for value in attention_values
    ]

    fmri_baseline_features = (
        all_merge.iloc[:, 3:1381].to_numpy().tolist()
    )
    fmri_twoyear_features = (
        all_merge.iloc[:, 1381:2760].to_numpy().tolist()
    )

    for id_ga, id_fa in zip(valid_id_merge, valid_id_merge_fa):
        g_dir_baseline = os.path.join(
            g_path,
            id_ga,
            "Baseline",
        )
        g_dir_two_year = os.path.join(
            g_path,
            id_ga,
            "Twoyear",
        )
        w_dir_baseline = os.path.join(
            w_path,
            id_fa,
            "ses-00A",
            "dti",
            "dti_FA",
        )
        w_dir_two_year = os.path.join(
            w_path,
            id_fa,
            "ses-02A",
            "dti",
            "dti_FA",
        )

        anat_dir_path_baseline = next(
            (
                os.path.join(g_dir_baseline, subdir)
                for subdir in os.listdir(g_dir_baseline)
                if subdir.startswith("anat_201")
                and os.path.isdir(
                    os.path.join(g_dir_baseline, subdir)
                )
            ),
            None,
        ) or next(
            (
                os.path.join(g_dir_baseline, subdir)
                for subdir in os.listdir(g_dir_baseline)
                if subdir.startswith("anat_NORM")
                and os.path.isdir(
                    os.path.join(g_dir_baseline, subdir)
                )
            ),
            None,
        )

        anat_dir_path_two_year = next(
            (
                os.path.join(g_dir_two_year, subdir)
                for subdir in os.listdir(g_dir_two_year)
                if subdir.startswith("anat_201")
                and os.path.isdir(
                    os.path.join(g_dir_two_year, subdir)
                )
            ),
            None,
        ) or next(
            (
                os.path.join(g_dir_two_year, subdir)
                for subdir in os.listdir(g_dir_two_year)
                if subdir.startswith("anat_NORM")
                and os.path.isdir(
                    os.path.join(g_dir_two_year, subdir)
                )
            ),
            None,
        )

        gray_paths_baseline.append(
            os.path.join(
                anat_dir_path_baseline,
                "smwc1pT1.nii",
            )
        )
        white_paths_baseline.append(
            os.path.join(
                w_dir_baseline,
                "tbdti32ch_FA.nii.gz",
            )
        )
        gray_paths_two_year.append(
            os.path.join(
                anat_dir_path_two_year,
                "smwc1pT1.nii",
            )
        )
        white_paths_two_year.append(
            os.path.join(
                w_dir_two_year,
                "tbdti32ch_FA.nii.gz",
            )
        )

    return (
        gray_paths_baseline,
        white_paths_baseline,
        gray_paths_two_year,
        white_paths_two_year,
        fmri_baseline_features,
        fmri_twoyear_features,
        valid_id_merge,
        list_cognition_values_truncated,
        list_attention_values_truncated,
    )


class MRI_Dataset(Dataset):
    def __init__(
        self,
        gray_paths_baseline,
        white_paths_baseline,
        gray_paths_two_year,
        white_paths_two_year,
        Baseline_mask_gray_base,
        Baseline_mask_white_base,
        TwoYear_mask_gray_two,
        TwoYear_mask_white_two,
        fmri_base,
        fmri_two,
        cognition,
        attention,
        subject_ids,
    ):
        self.gray_paths_baseline = gray_paths_baseline
        self.white_paths_baseline = white_paths_baseline
        self.gray_paths_two_year = gray_paths_two_year
        self.white_paths_two_year = white_paths_two_year

        self.gray_base_mask = Baseline_mask_gray_base
        self.white_base_mask = Baseline_mask_white_base
        self.gray_two_mask = TwoYear_mask_gray_two
        self.white_two_mask = TwoYear_mask_white_two

        self.fmri_base = fmri_base
        self.fmri_two = fmri_two
        self.cognition = cognition
        self.attention = attention
        self.subject_ids = [str(subject_id) for subject_id in subject_ids]

    def __len__(self):
        return len(self.gray_paths_baseline)

    def __getitem__(self, idx):
        gray_baseline_path = self.gray_paths_baseline[idx]
        white_baseline_path = self.white_paths_baseline[idx]
        gray_two_year_path = self.gray_paths_two_year[idx]
        white_two_year_path = self.white_paths_two_year[idx]

        gray_baseline_img = nib.load(
            gray_baseline_path
        ).get_fdata()
        white_baseline_img = nib.load(
            white_baseline_path
        ).get_fdata()
        gray_two_year_img = nib.load(
            gray_two_year_path
        ).get_fdata()
        white_two_year_img = nib.load(
            white_two_year_path
        ).get_fdata()

        gray_baseline_img_masked = (
            gray_baseline_img * self.gray_base_mask
        )
        white_baseline_img_masked = (
            white_baseline_img * self.white_base_mask
        )
        gray_two_year_img_masked = (
            gray_two_year_img * self.gray_two_mask
        )
        white_two_year_img_masked = (
            white_two_year_img * self.white_two_mask
        )

        gray_baseline_img_masked_un = torch.tensor(
            gray_baseline_img_masked,
            dtype=torch.float32,
        ).unsqueeze(0)

        white_baseline_img_masked_un = torch.tensor(
            white_baseline_img_masked,
            dtype=torch.float32,
        ).unsqueeze(0)

        gray_two_year_img_masked_un = torch.tensor(
            gray_two_year_img_masked,
            dtype=torch.float32,
        ).unsqueeze(0)

        white_two_year_img_masked_un = torch.tensor(
            white_two_year_img_masked,
            dtype=torch.float32,
        ).unsqueeze(0)

        fmri_base = self.fmri_base[idx]
        fmri_two = self.fmri_two[idx]
        pred_cog = self.cognition[idx]
        pred_attn = self.attention[idx]
        subject_id = self.subject_ids[idx]

        return (
            gray_baseline_img_masked_un,
            white_baseline_img_masked_un,
            gray_two_year_img_masked_un,
            white_two_year_img_masked_un,
            fmri_base,
            fmri_two,
            pred_cog,
            pred_attn,
            subject_id,
        )