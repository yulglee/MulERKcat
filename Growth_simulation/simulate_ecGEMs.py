import json
import os
import re
import sys
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# =========================
# 0. 自动识别当前脚本所在目录并添加自定义 cobra 路径
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

COBRA_SOURCE_PATH = os.path.join(BASE_DIR, "cobra-0.30.0", "src")
sys.path.insert(0, COBRA_SOURCE_PATH)

import cobra  # noqa: E402


# =========================
# 1. 路径与全局配置（相对路径自动拼接）
# =========================
EXCEL_FILE_PATH = os.path.join(BASE_DIR, "Original_data.xlsx")
EXCEL_SHEET_NAME = "Supplementary Table 5"

# 默认使用 MulERKcat-ecGEMs；如需切换为 DLKcat-ecGEMs，注释本行并取消下一行注释
MODEL_PATH_TEMPLATE = os.path.join(
    BASE_DIR, "ecGEMs_python_MulERKcat", "python_emodel_{}_MulERKCat.json"
)
# MODEL_PATH_TEMPLATE = os.path.join(
#     BASE_DIR, "ecGEMs_python_DL", "python_emodel_{}_DL.json"
# )

PROTEIN_POOL_MAP = {
    "species_model_name": -230,
}

CARBON_SOURCE_LIST = [
    "acetate", "D-arabinose", "D-fructose", "D-galactose", "D-glucose",
    "D-mannose", "D-xylose", "ethanol", "glycerol",
    "lactose", "maltose", "methanol", "(S)-lactate", "succinate", "sucrose",
]

COLUMN_KEYWORDS: Dict[str, List[str]] = {
    "growth_rate": ["growth rate"],
    "cultivation_mode": ["Cultivationmode"],
    "species": ["specis"],
    "species_model": ["species_model"],
    "media_setup_model": ["media_setup_model"],
    "carbon": ["carbon"],
    "mw_carbon": ["MW of carbon"],
    "media": ["media"],
    "umax": ["µmax"],
    "rsubstrate_gg": ["rsubstrate(gg"],
    "rsub_mmol": ["rsub(mmol"],
    "racetate": ["racetate"],
    "rethanol": ["rethanol"],
    "rglycerol": ["rglycerol"],
    "rpyruvate": ["rpyruvate"],
    "racetylethanol": ["racetylethanol"],
    "qco2": ["qCO2"],
    "qo2": ["qO2"],
    "yield_col": ["Yield"],
    "yxs": ["YX/S"],
    "yethys": ["YETH/YS"],
    "temp": ["temp"],
    "ph": ["ph"],
    "aerobic": ["aerobic"],
    "ref": ["REF"],
    "original_ref": ["original REF"],
    "notes": ["Notes"],
}

BASE_REACTION_NAME_MAP: Dict[str, str] = {
    "biomass": "biomass pseudoreaction",
    "acetate_exchange": "acetate exchange",
    "ethanol_exchange": "ethanol exchange",
    "glycerol_exchange": "glycerol exchange",
    "pyruvate_exchange": "pyruvate exchange",
    "ethyl_acetate_exchange": "ethyl acetate exchange",
    "co2_exchange": "carbon dioxide exchange",
    "oxygen_exchange": "oxygen exchange",
    "protein_pool_exchange": "EX_protein_pool",
}

OUTPUT_FLUX_MAPPING: List[Tuple[str, str]] = [
    ("simulated_rsub", "carbon_exchange"),
    ("simulated_qo2", "oxygen_exchange"),
    ("simulated_qco2", "co2_exchange"),
    ("simulated_racetate", "acetate_exchange"),
    ("simulated_rethanol", "ethanol_exchange"),
    ("simulated_rglycerol", "glycerol_exchange"),
    ("simulated_rpyruvate", "pyruvate_exchange"),
    ("simulated_rethyl_acetate", "ethyl_acetate_exchange"),
    ("simulated_protein_pool", "protein_pool_exchange"),
]

MODEL_CACHE: Dict[str, cobra.Model] = {}


# =========================
# 2. 基础工具函数
# =========================
def is_missing(x: Any) -> bool:
    if pd.isna(x):
        return True
    if isinstance(x, str) and x.strip() == "":
        return True
    return False


def safe_float(x: Any) -> float:
    if is_missing(x):
        return np.nan
    try:
        if isinstance(x, str):
            x = re.split(r"±|\+/-", x.strip())[0].strip()
        return float(x)
    except Exception:
        return np.nan


def find_column(df_columns: List[str], keywords: List[str]) -> Optional[str]:
    for col in df_columns:
        col_low = col.lower()
        if all(k.lower() in col_low for k in keywords):
            return col
    return None


def normalize_cultivation_mode(mode: Any) -> str:
    if is_missing(mode):
        return ""
    m = str(mode).strip().lower()
    if m in ["continuous", "chemostat"]:
        return "chemostat"
    if m == "batch":
        return "batch"
    return m


def normalize_aerobic_condition(aero: Any) -> str:
    if is_missing(aero):
        return ""
    a = str(aero).strip().lower()
    if "anaerobic" in a:
        return "anaerobic"
    if "aerobic" in a:
        return "aerobic"
    return a


def convert_g_to_mmol(rate_g_per_gdw_h: Any, mw: Any) -> float:
    rate = safe_float(rate_g_per_gdw_h)
    mw_val = safe_float(mw)
    if np.isnan(rate) or np.isnan(mw_val) or mw_val == 0:
        return np.nan
    return rate / mw_val * 1000.0


def get_reaction_id(model: cobra.Model, reaction_name: str) -> Optional[str]:
    for rxn in model.reactions:
        if rxn.name == reaction_name:
            return rxn.id
    return None


def get_row_val(row: pd.Series, col_name: Optional[str]) -> Any:
    return row[col_name] if col_name else None


# =========================
# 3. 模型加载与反应映射
# =========================
def load_ecgem_model(species_model_name: str) -> cobra.Model:
    """按物种加载已保存的 ecGEM 模型，优先复用内存缓存以避免重复读取 JSON。"""
    if species_model_name in MODEL_CACHE:
        return deepcopy(MODEL_CACHE[species_model_name])

    model_path = MODEL_PATH_TEMPLATE.format(species_model_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    print(f"正在加载模型 {species_model_name}...")
    model = cobra.io.load_json_model(model_path)

    sol = model.optimize()
    if sol.status != "optimal":
        print(f"[Warning] {species_model_name} 初始模型未得到 optimal 状态")

    MODEL_CACHE[species_model_name] = deepcopy(model)
    return deepcopy(model)


def build_reaction_mappings_for_row(
    model: cobra.Model,
    carbon_source_raw: str,
) -> Tuple[Dict[str, Optional[str]], Dict[str, Optional[str]]]:
    """根据当前模型与碳源构建反应 ID 映射及非当前碳源映射（无全局状态污染）。"""
    reaction_mapping: Dict[str, Optional[str]] = {
        key: get_reaction_id(model, rxn_name)
        for key, rxn_name in BASE_REACTION_NAME_MAP.items()
    }
    reaction_mapping["carbon_exchange"] = (
        get_reaction_id(model, f"{carbon_source_raw} exchange")
        if carbon_source_raw in CARBON_SOURCE_LIST
        else None
    )

    non_model_carbon_source_dict: Dict[str, Optional[str]] = {
        carbon: get_reaction_id(model, f"{carbon} exchange")
        for carbon in CARBON_SOURCE_LIST
        if carbon != carbon_source_raw
    }
    return reaction_mapping, non_model_carbon_source_dict


# =========================
# 4. 实验表格读取与解析
# =========================
def load_experiment_table(
    file_path: str,
    sheet_name: str,
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """读取精简后的实验数据表并建立列映射。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"实验表格文件不存在: {file_path}")

    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in df.columns]

    colmap = {key: find_column(df.columns, kws) for key, kws in COLUMN_KEYWORDS.items()}
    if colmap["umax"] is None:
        colmap["umax"] = find_column(df.columns, ["max"])

    print(f"已读取 {file_path} [{sheet_name}]，共 {len(df)} 条记录、{len(df.columns)} 列。")
    print("识别到的列映射：")
    for k, v in colmap.items():
        print(f"  {k:20s} -> {v}")

    return df, colmap


def parse_experiment_row(
    idx: int,
    row: pd.Series,
    colmap: Dict[str, Optional[str]],
) -> Dict[str, Any]:
    """将单行实验记录解析为结构化配置、约束、对比目标与仿真策略。"""
    raw_cultivation_mode = get_row_val(row, colmap["cultivation_mode"])
    cultivation_mode = normalize_cultivation_mode(raw_cultivation_mode)

    raw_aerobic_cond = get_row_val(row, colmap["aerobic"])
    aerobic_cond = normalize_aerobic_condition(raw_aerobic_cond)

    carbon_source_raw = get_row_val(row, colmap["carbon"])
    species_model_name = get_row_val(row, colmap["species_model"])

    sim_setup = {
        "row_id": idx,
        "species": get_row_val(row, colmap["species"]),
        "species_model": species_model_name,
        "cultivation_mode_raw": raw_cultivation_mode,
        "cultivation_mode": cultivation_mode,
        "media_setup_model": get_row_val(row, colmap["media_setup_model"]),
        "media": get_row_val(row, colmap["media"]),
        "carbon_source": carbon_source_raw,
        "mw_carbon": get_row_val(row, colmap["mw_carbon"]),
        "temperature": get_row_val(row, colmap["temp"]),
        "pH": get_row_val(row, colmap["ph"]),
        "aerobic_raw": raw_aerobic_cond,
        "aerobic": aerobic_cond,
        "reference": get_row_val(row, colmap["ref"]),
        "original_reference": get_row_val(row, colmap["original_ref"]),
        "notes": get_row_val(row, colmap["notes"]),
    }

    # 1) 约束条件
    constraints: Dict[str, Any] = {}
    growth_rate_val = safe_float(get_row_val(row, colmap["growth_rate"]))
    if cultivation_mode == "chemostat" and not np.isnan(growth_rate_val):
        constraints["fixed_growth_rate"] = growth_rate_val

    if aerobic_cond in ["aerobic", "anaerobic"]:
        constraints["oxygen_condition"] = aerobic_cond

    protein_pool_value = PROTEIN_POOL_MAP.get("species_model_name", -230 * 0.5)
    if protein_pool_value is not None:
        constraints["protein_pool_value"] = protein_pool_value

    # 2) 实验比较项
    compare_targets: Dict[str, Any] = {}
    rsubstrate_gg_val = safe_float(get_row_val(row, colmap["rsubstrate_gg"]))
    rsub_mmol_val = safe_float(get_row_val(row, colmap["rsub_mmol"]))
    mw_val = safe_float(get_row_val(row, colmap["mw_carbon"]))

    if not np.isnan(rsub_mmol_val):
        compare_targets["experimental_rsub_mmol_gdw_h"] = rsub_mmol_val
        compare_targets["experimental_rsub_source"] = "rsub(mmolg−1h−1)"
    elif not np.isnan(rsubstrate_gg_val) and not np.isnan(mw_val):
        converted = convert_g_to_mmol(rsubstrate_gg_val, mw_val)
        if not np.isnan(converted):
            compare_targets["experimental_rsub_mmol_gdw_h"] = converted
            compare_targets["experimental_rsub_source"] = "converted_from_rsubstrate(gg−1h−1)"
        compare_targets["experimental_rsubstrate_gg_gdw_h"] = rsubstrate_gg_val

    compare_candidate_map = {
        "experimental_growth_rate": colmap["growth_rate"],
        "experimental_umax": colmap["umax"],
        "experimental_racetate": colmap["racetate"],
        "experimental_rethanol": colmap["rethanol"],
        "experimental_rglycerol": colmap["rglycerol"],
        "experimental_rpyruvate": colmap["rpyruvate"],
        "experimental_racetylethanol": colmap["racetylethanol"],
        "experimental_qco2": colmap["qco2"],
        "experimental_qo2": colmap["qo2"],
        "experimental_yield": colmap["yield_col"],
        "experimental_yxs": colmap["yxs"],
        "experimental_yethys": colmap["yethys"],
    }
    for out_name, col_name in compare_candidate_map.items():
        if col_name is not None:
            val = row[col_name]
            if not is_missing(val):
                compare_targets[out_name] = val

    # 3) 仿真策略
    if cultivation_mode == "chemostat":
        simulation_strategy = {
            "objective": "minimize_substrate_uptake",
            "growth_fixed": True,
        }
    else:
        simulation_strategy = {
            "objective": "maximize_growth",
            "growth_fixed": False,
        }

    return {
        "row_id": idx,
        "sim_setup": sim_setup,
        "constraints": constraints,
        "compare_targets": compare_targets,
        "simulation_strategy": simulation_strategy,
    }


# =========================
# 5. 模型约束设置与单条 FBA
# =========================
def set_medium(
    model: cobra.Model,
    media_setup_model: Any,
    media_description: Any,
    reaction_mapping: Dict[str, Optional[str]],
) -> cobra.Model:
    """保留培养基接口，当前不修改培养基交换边界。"""
    return model


def set_carbon_source(
    model: cobra.Model,
    carbon_source: Any,
    reaction_mapping: Dict[str, Optional[str]],
    default_lb: float = -1000.0,
    default_ub: float = 0.0,
) -> cobra.Model:
    carbon_rxn_id = reaction_mapping.get("carbon_exchange")
    if carbon_rxn_id is None:
        return model

    rxn = model.reactions.get_by_id(carbon_rxn_id)
    rxn.lower_bound = default_lb
    rxn.upper_bound = default_ub
    return model


def set_non_model_carbon_sources(
    model: cobra.Model,
    non_model_carbon_source_dict: Optional[Dict[str, Optional[str]]],
) -> cobra.Model:
    if non_model_carbon_source_dict is None:
        return model

    for rxn_id in non_model_carbon_source_dict.values():
        if rxn_id is None:
            continue
        try:
            rxn = model.reactions.get_by_id(rxn_id)
            rxn.lower_bound = 0.0
            rxn.upper_bound = 1000.0
        except Exception:
            continue
    return model


def set_oxygen_condition(
    model: cobra.Model,
    oxygen_condition: str,
    reaction_mapping: Dict[str, Optional[str]],
    aerobic_o2_lb: float = -1000.0,
) -> cobra.Model:
    o2_rxn_id = reaction_mapping.get("oxygen_exchange")
    if o2_rxn_id is None:
        return model

    o2_rxn = model.reactions.get_by_id(o2_rxn_id)
    if oxygen_condition == "anaerobic":
        o2_rxn.lower_bound = 0.0
        o2_rxn.upper_bound = 0.0
    elif oxygen_condition == "aerobic":
        o2_rxn.lower_bound = aerobic_o2_lb
        o2_rxn.upper_bound = 0.0
    return model


def set_protein_pool(
    model: cobra.Model,
    protein_pool_value: Any,
    reaction_mapping: Dict[str, Optional[str]],
) -> cobra.Model:
    if protein_pool_value is None or pd.isna(protein_pool_value):
        return model

    protein_pool_rxn_id = reaction_mapping.get("protein_pool_exchange")
    if protein_pool_rxn_id is None:
        return model

    rxn = model.reactions.get_by_id(protein_pool_rxn_id)
    rxn.lower_bound = protein_pool_value
    return model


def run_fba_for_one_record(
    model: cobra.Model,
    parsed_record: Dict[str, Any],
    reaction_mapping: Dict[str, Optional[str]],
    non_model_carbon_source_dict: Optional[Dict[str, Optional[str]]] = None,
    do_protein_pool_minimization_for_chemostat: bool = False,
) -> Dict[str, Any]:
    m = deepcopy(model)
    constraints = parsed_record["constraints"]
    strategy = parsed_record["simulation_strategy"]
    setup = parsed_record["sim_setup"]

    cultivation_mode = setup.get("cultivation_mode", "")
    oxygen_condition = constraints.get("oxygen_condition", "")
    # protein_pool_value = constraints.get("protein_pool_value", None)

    # 1. 设置培养基 / 碳源 / 非当前碳源 / 氧气 / 蛋白池
    m = set_medium(
        model=m,
        media_setup_model=setup.get("media_setup_model", None),
        media_description=setup.get("media", None),
        reaction_mapping=reaction_mapping,
    )
    m = set_carbon_source(
        model=m,
        carbon_source=setup.get("carbon_source", None),
        reaction_mapping=reaction_mapping,
        default_lb=-1000.0,
        default_ub=0.0,
    )
    m = set_non_model_carbon_sources(m, non_model_carbon_source_dict)
    m = set_oxygen_condition(
        model=m,
        oxygen_condition=oxygen_condition,
        reaction_mapping=reaction_mapping,
        aerobic_o2_lb=-1000.0,
    )
    # m = set_protein_pool(
    #     model=m,
    #     protein_pool_value=protein_pool_value,
    #     reaction_mapping=reaction_mapping,
    # )

    biomass_rxn_id = reaction_mapping.get("biomass")
    carbon_rxn_id = reaction_mapping.get("carbon_exchange")
    protein_pool_rxn_id = reaction_mapping.get("protein_pool_exchange")

    # 2. 连续培养固定 growth
    if "fixed_growth_rate" in constraints:
        biomass_rxn = m.reactions.get_by_id(biomass_rxn_id)
        mu = constraints["fixed_growth_rate"]
        biomass_rxn.lower_bound = mu
        biomass_rxn.upper_bound = mu

    # 3. 设置目标函数并求解
    if strategy["objective"] == "maximize_growth":
        if biomass_rxn_id is None:
            raise ValueError("Batch 模式下缺少 biomass 反应 ID")
        m.objective = biomass_rxn_id
        m.objective_direction = "max"
        sol = m.optimize()

    elif strategy["objective"] == "minimize_substrate_uptake":
        if carbon_rxn_id is None:
            raise ValueError("Chemostat 模式下缺少 carbon_exchange 反应 ID")
        tol = 1e-6
        exp_umax = parsed_record["compare_targets"]["experimental_umax"]
        biomass_reaction = m.reactions.get_by_id(biomass_rxn_id)
        biomass_reaction.lower_bound = exp_umax - tol
        biomass_reaction.upper_bound = exp_umax + tol

        m.objective = carbon_rxn_id
        m.objective_direction = "min"
        sol = m.optimize()

        if (
            do_protein_pool_minimization_for_chemostat
            and sol.status == "optimal"
            and protein_pool_rxn_id is not None
        ):
            carbon_flux_opt = sol.fluxes[carbon_rxn_id]
            m2 = deepcopy(m)
            carbon_rxn = m2.reactions.get_by_id(carbon_rxn_id)
            carbon_rxn.lower_bound = carbon_flux_opt - tol
            carbon_rxn.upper_bound = carbon_flux_opt + tol

            m2.objective = protein_pool_rxn_id
            m2.objective_direction = "min"
            sol2 = m2.optimize()
            if sol2.status == "optimal":
                sol = sol2
    else:
        raise ValueError(f"未知目标函数类型: {strategy['objective']}")

    # 4. 提取仿真结果
    result: Dict[str, Any] = {
        "row_id": parsed_record["row_id"],
        "status": sol.status,
        "objective_value": sol.objective_value if sol.status == "optimal" else np.nan,
        "simulation_mode": cultivation_mode,
    }

    if sol.status == "optimal":
        fluxes = sol.fluxes
        if biomass_rxn_id is not None and biomass_rxn_id in fluxes.index:
            result["simulated_growth_rate"] = fluxes[biomass_rxn_id]

        for out_name, rxn_key in OUTPUT_FLUX_MAPPING:
            rxn_id = reaction_mapping.get(rxn_key)
            if rxn_id is not None and rxn_id in fluxes.index:
                result[out_name] = fluxes[rxn_id]

    return result


# =========================
# 6. 结果保存与主流程
# =========================
def simulate_parsed_record(parsed_record: Dict[str, Any]) -> Dict[str, Any]:
    """对单条已解析记录执行模型加载、反应映射和 FBA 仿真。"""
    setup = parsed_record["sim_setup"]
    species_model_name = setup["species_model"]
    carbon_source_raw = setup["carbon_source"]
    cultivation_mode = setup["cultivation_mode"]
    aerobic_cond = setup["aerobic"]
    row_id = parsed_record["row_id"]

    base_info = {
        "row_id": row_id,
        "species_model": species_model_name,
        "carbon_source": carbon_source_raw,
        "cultivation_mode": cultivation_mode,
        "aerobic": aerobic_cond,
    }

    try:
        if is_missing(species_model_name):
            raise ValueError("species_model 为空")

        current_model = load_ecgem_model(species_model_name)
        reaction_mapping, non_model_carbon_source_dict = build_reaction_mappings_for_row(
            model=current_model,
            carbon_source_raw=carbon_source_raw,
        )

        sim_result = run_fba_for_one_record(
            model=current_model,
            parsed_record=parsed_record,
            reaction_mapping=reaction_mapping,
            non_model_carbon_source_dict=non_model_carbon_source_dict,
            do_protein_pool_minimization_for_chemostat=False,
        )

        return {
            **base_info,
            **sim_result,
            **parsed_record["compare_targets"],
        }
    except Exception as e:
        return {
            **base_info,
            "status": f"error: {str(e)}",
        }


def save_results(
    records: List[Dict[str, Any]],
    simulation_results: List[Dict[str, Any]],
) -> None:
    parsed_csv_path = os.path.join(BASE_DIR, "fba_condition_parsed_0.csv")
    parsed_json_path = os.path.join(BASE_DIR, "fba_condition_parsed.json_0")
    sim_csv_path = os.path.join(BASE_DIR, "fba_simulation_results_vs_experiment_0.csv")

    parsed_df = pd.DataFrame(
        {
            "row_id": [r["row_id"] for r in records],
            "species_model": [r["sim_setup"]["species_model"] for r in records],
            "cultivation_mode": [r["sim_setup"]["cultivation_mode"] for r in records],
            "carbon_source": [r["sim_setup"]["carbon_source"] for r in records],
            "aerobic": [r["sim_setup"]["aerobic"] for r in records],
            "constraints": [json.dumps(r["constraints"], ensure_ascii=False) for r in records],
            "compare_targets": [json.dumps(r["compare_targets"], ensure_ascii=False) for r in records],
            "simulation_strategy": [json.dumps(r["simulation_strategy"], ensure_ascii=False) for r in records],
        }
    )
    parsed_df.to_csv(parsed_csv_path, index=False, encoding="utf-8-sig")

    with open(parsed_json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    sim_df = pd.DataFrame(simulation_results)
    sim_df.to_csv(sim_csv_path, index=False, encoding="utf-8-sig")

    print("已保存:")
    print(f" - {parsed_csv_path}")
    print(f" - {parsed_json_path}")
    print(f" - {sim_csv_path}")
    print(sim_df.head())


def main() -> None:
    df, colmap = load_experiment_table(EXCEL_FILE_PATH, EXCEL_SHEET_NAME)

    records: List[Dict[str, Any]] = []
    simulation_results: List[Dict[str, Any]] = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Row-wise FBA"):
        parsed_record = parse_experiment_row(idx, row, colmap)
        records.append(parsed_record)

        merged_result = simulate_parsed_record(parsed_record)
        simulation_results.append(merged_result)

    save_results(records, simulation_results)


if __name__ == "__main__":
    main()