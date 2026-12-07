import pandas as pd
import numpy as np
import re
from scipy import stats


#################################################################################
# 
# Iniital Loading data
#
#################################################################################
resuscitation_cols = [
    "Resuscitation Done",
    "Resuscitation Suction+O2",
    "Resuscitation Bag and Mask+O2",
    "Resuscitation Intubation"
]

def load_and_prep(path):
    # a) Read once, but tell pandas to hand you raw text for your resus columns
    df = pd.read_csv(
        path,
        na_values=["", "NA"],             # default NA for everything else
        converters={c: lambda x: x for c in resuscitation_cols},
        encoding="latin1"
    )
    # b) Drop any Unnamed columns
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    # c) Truncate to first 222 rows (if that’s really what you want)
    df = df.iloc[:222].reset_index(drop=True)
    # d) Replace "None"→"No", then blank/whitespace→NaN, **preserving real NaNs**
    df[resuscitation_cols] = (
        df[resuscitation_cols]
        .replace(r'^\s*$', pd.NA, regex=True)
    )
    # whitespace-only cells are missing in EVERY column, not just resuscitation: one EMR
    # Length cell held a lone space and was counted as recorded (JMIR round-2 audit)
    df = df.replace(r'^\s*$', pd.NA, regex=True)
    return df

# Load both data sets
pb_initial  = load_and_prep("PB.csv")
emr_initial = load_and_prep("EMR.csv")

# Re-pair mismatched September records and drop pair 072 (site-team confirmation;
# see pair_corrections.py). Rows are paired by position from here on.
import pair_corrections
pb_initial, emr_initial = pair_corrections.apply(pb_initial, emr_initial)

# ─── Add composite Resuscitation column ────────────────────────────────────────
for df in (pb_initial, emr_initial):
    df["Resuscitation"] = (
        df[resuscitation_cols]
        .notna()
        .any(axis=1)
        # mark complete rows as True, incomplete as NA
        .map(lambda x: True if x else pd.NA)
    )


#################################################################################
# 
# Completeness
#
#################################################################################

def compute_completeness(df):
    """% non-missing per column."""
    return df.notna().mean() * 100

# Compute completeness
pb_completeness = compute_completeness(pb_initial)
emr_completeness = compute_completeness(emr_initial)

# Create a DataFrame for completeness percentages
final_df = pd.DataFrame({
    "Completeness_PB": pb_completeness,
    "Completeness_EMR": emr_completeness
})

# Add a column for the difference between the two
final_df["Completeness_Difference"] = final_df["Completeness_PB"] - final_df["Completeness_EMR"]

# ─── Collapse Resuscitation completeness ────────────────────────────────────────

# 1) Compute group completeness
resus_pb = pb_initial[resuscitation_cols].notna().any(axis=1).mean() * 100
resus_emr = emr_initial[resuscitation_cols].notna().any(axis=1).mean() * 100

# 2) Drop the four individual rows
final_df = final_df.drop(resuscitation_cols, errors='ignore')

# 3) Insert our single Resuscitation row
final_df.loc["Resuscitation", ["Completeness_PB", "Completeness_EMR"]] = [resus_pb, resus_emr]
final_df.loc["Resuscitation", "Completeness_Difference"] = resus_pb - resus_emr

#################################################################################
# 
# Validity
#
#################################################################################

# Function to replace logical NA with string "NA"
def replace_logical_na(df):
    return df.map(lambda x: "NA" if pd.isna(x) else x)

# Function to check validity
def check_validity(df, valid_df, col, pattern=None, valid_values=None, allow_numeric=False):
    if col not in df.columns:
        return valid_df
    
    valid_df[col] = ~df[col].isna()
    
    if pattern:
        valid_df[col] = df[col].astype(str).str.match(pattern, na=False)
    
    if valid_values:
        valid_df[col] = df[col].isin(valid_values)
    
    if allow_numeric:
        valid_df[col] = df[col].apply(lambda x: pd.to_numeric(x, errors='coerce')).notna()
    
    return valid_df

# Function to check validity without converting NA to False
def check_validity_wo_na(df, valid_df, col, pattern=None, valid_values=None, allow_numeric=False):
    if col not in df.columns:
        return valid_df
    
    # Start with all values as NA
    valid_df[col] = pd.NA
    
    # Consider both pandas NA and string "NA" as missing values
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        # Initialize with True for non-NA values
        valid_df.loc[non_na_mask, col] = True
        
        if pattern:
            # Apply regex pattern only to non-NA values
            pattern_match = df.loc[non_na_mask, col].astype(str).str.match(pattern, na=False)
            valid_df.loc[non_na_mask, col] = valid_df.loc[non_na_mask, col] & pattern_match
        
        if valid_values:
            # Check against valid values only for non-NA values
            values_match = df.loc[non_na_mask, col].isin(valid_values)
            valid_df.loc[non_na_mask, col] = valid_df.loc[non_na_mask, col] & values_match
        
        if allow_numeric:
            # Check numeric conversion only for non-NA values
            numeric_valid = df.loc[non_na_mask, col].apply(lambda x: pd.to_numeric(x, errors='coerce')).notna()
            valid_df.loc[non_na_mask, col] = valid_df.loc[non_na_mask, col] & numeric_valid
    
    return valid_df

# Function to apply special categorical transformations before validation
def apply_special_categorical_validation(df, valid_df, col, transformations, valid_values):
    if col not in df.columns:
        return valid_df
    df[col] = df[col].replace(transformations)
    valid_df[col] = df[col].isin(valid_values) | df[col].isna()
    return valid_df

# Function to apply special categorical transformations preserving NA values
def apply_special_categorical_validation_wo_na(df, valid_df, col, transformations, valid_values):
    if col not in df.columns:
        return valid_df
    
    # Start with all values as NA
    valid_df[col] = pd.NA
    
    # Only apply transformations and validation to non-NA values
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        # Apply transformations to a copy of the dataframe (only for non-NA values)
        transformed_values = df[col].copy()
        transformed_values.loc[non_na_mask] = transformed_values.loc[non_na_mask].replace(transformations)
        
        # Check if transformed values are in valid_values
        valid_mask = transformed_values.loc[non_na_mask].isin(valid_values)
        
        # Assign True/False to non-NA values in valid_df
        valid_df.loc[non_na_mask, col] = valid_mask
    
    return valid_df

# Function to check numeric values with optional units
def check_numeric_with_units(df, valid_df, col, valid_units=None):
    if col not in df.columns:
        return valid_df

    # Convert column to string for regex matching
    col_values = df[col].astype(str)

    # Base numeric pattern: allows integers or decimals (negative allowed)
    base_pattern = r"^\s*-?\d+(\.\d+)?\s*$"

    # If units are defined, allow either a number alone OR a number followed by the correct unit
    if valid_units:
        unit_pattern = r"(" + "|".join(re.escape(unit) for unit in valid_units) + r")"
        full_pattern = rf"^\s*-?\d+(\.\d+)?\s*{unit_pattern}\s*$"
        valid_df[col] = col_values.str.match(base_pattern, na=False) | col_values.str.match(full_pattern, na=False)
    else:
        # If no units are expected, just check if it's a valid number
        valid_df[col] = col_values.str.match(base_pattern, na=False)

    return valid_df

# Function to check numeric values with optional units while preserving NA values
def check_numeric_with_units_wo_na(df, valid_df, col, valid_units=None):
    if col not in df.columns:
        return valid_df
    
    # Start with all values as NA
    valid_df[col] = pd.NA
    
    # Only evaluate non-NA values
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        # Convert values to string for regex matching
        col_values = df.loc[non_na_mask, col].astype(str)
        
        # Base numeric pattern: allows integers or decimals (negative allowed)
        base_pattern = r"^\s*-?\d+(\.\d+)?\s*$"
        
        # If units are defined, allow a number alone OR a number followed by the correct unit
        if valid_units:
            unit_pattern = r"(" + "|".join(re.escape(unit) for unit in valid_units) + r")"
            full_pattern = rf"^\s*-?\d+(\.\d+)?\s*{unit_pattern}\s*$"
            valid_df.loc[non_na_mask, col] = col_values.str.match(base_pattern, na=False) | col_values.str.match(full_pattern, na=False)
        else:
            # If no units are expected, just check if it's a valid number
            valid_df.loc[non_na_mask, col] = col_values.str.match(base_pattern, na=False)
    
    return valid_df

# Function to validate dates (DD/MM/YYYY or D/M/YY)
def validate_dates(df, valid_df, col):
    if col not in df.columns:
        return valid_df
    
    date_pattern = r"^((0?[1-9])|([12][0-9])|30|31)/((0?[1-9])|(1[0-2]))/(\d{2}|\d{4})$"
    
    valid_df[col] = df[col].astype(str).str.match(date_pattern, na=False) | df[col].isna()
    
    return valid_df

# Function to validate dates (DD/MM/YYYY or D/M/YY) while preserving NA values
def validate_dates_wo_na(df, valid_df, col):
    if col not in df.columns:
        return valid_df
    
    # Start with all values as NA
    valid_df[col] = pd.NA
    
    # Only evaluate non-NA values
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        # Define date pattern
        date_pattern = r"^((0?[1-9])|([12][0-9])|30|31)/((0?[1-9])|(1[0-2]))/(\d{2}|\d{4})$"
        
        # Check pattern match only for non-NA values
        valid_df.loc[non_na_mask, col] = df.loc[non_na_mask, col].astype(str).str.match(date_pattern, na=False)
    
    return valid_df

# Function to validate times (H:MM am/pm or HH:MM am/pm)
def validate_times(df, valid_df, col):
    if col not in df.columns:
        return valid_df

    time_pattern = r"^\d{1,2}:\d{2}\s*(am|pm)$"
    
    valid_df[col] = df[col].astype(str).str.match(time_pattern, na=False) | df[col].isna()
    
    return valid_df

# Function to validate times (H:MM am/pm or HH:MM am/pm) while preserving NA values
def validate_times_wo_na(df, valid_df, col):
    if col not in df.columns:
        return valid_df
    
    # Start with all values as NA
    valid_df[col] = pd.NA
    
    # Only evaluate non-NA values
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        # Define time pattern
        time_pattern = r"^\d{1,2}:\d{2}\s*(am|pm)$"
        
        # Check pattern match only for non-NA values
        valid_df.loc[non_na_mask, col] = df.loc[non_na_mask, col].astype(str).str.match(time_pattern, na=False)
    
    return valid_df

# Function to extract maturity values (weeks, days, range_weeks)
def extract_maturity_values(df, col):
    if col not in df.columns:
        return pd.DataFrame(index=df.index)

    # Extract weeks value
    weeks_pattern = r"^\s*(>?[0-9]{2})\s*weeks?"
    weeks_values = df[col].astype(str).str.extract(weeks_pattern, flags=re.IGNORECASE)[0]

    # Extract days value (XX weeks + #D)
    days_pattern = r"\+\s*(\d)D"
    days_values = df[col].astype(str).str.extract(days_pattern, flags=re.IGNORECASE)[0]

    # Extract upper week value for ranges (XX weeks - XX weeks)
    range_pattern = r"-\s*([0-9]{2})\s*weeks?"
    upper_weeks_values = df[col].astype(str).str.extract(range_pattern, flags=re.IGNORECASE)[0]

    # **Ensure empty values are treated as NaN**
    upper_weeks_values.replace("", np.nan, inplace=True)

    extracted_df = pd.DataFrame({
        f"{col}_weeks": weeks_values,
        f"{col}_days": days_values,
        f"{col}_range_weeks": upper_weeks_values
    })
    
    return extracted_df

# Function to validate Maturity by Date
def validate_maturity_by_date(df, valid_df, col):
    if col not in df.columns:
        return valid_df
    
    extracted_values = extract_maturity_values(df, col)
    
    extracted_values[f"{col}_weeks_valid"] = extracted_values[f"{col}_weeks"].notna() & ~df[col].astype(str).str.contains(r"^\s*[\+>]", regex=True, na=False)
    extracted_values[f"{col}_days_valid"] = extracted_values[f"{col}_days"].isna() | extracted_values[f"{col}_days"].str.isnumeric()
    extracted_values[f"{col}_range_weeks_valid"] = extracted_values[f"{col}_range_weeks"].isna()  # Always invalid if present

    # Interleave columns properly
    ordered_columns = []
    for base_col in ["weeks", "days", "range_weeks"]:
        ordered_columns.append(f"{col}_{base_col}")
        ordered_columns.append(f"{col}_{base_col}_valid")

    valid_df = pd.concat([valid_df, extracted_values[ordered_columns]], axis=1)
    
    return valid_df

# Function to validate Maturity by Date while preserving NA values
def validate_maturity_by_date_wo_na(df, valid_df, col):
    if col not in df.columns:
        return valid_df
    
    # Extract maturity values as before
    extracted_values = extract_maturity_values(df, col)
    
    # Initialize columns with NA
    extracted_values[f"{col}_weeks_valid"] = pd.NA
    extracted_values[f"{col}_days_valid"] = pd.NA
    extracted_values[f"{col}_range_weeks_valid"] = pd.NA
    
    # Identify non-NA rows in the original column
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        # For the maturity column, weeks MUST be present for validity
        weeks_present = ~extracted_values[f"{col}_weeks"].isna() & non_na_mask
        extracted_values.loc[non_na_mask, f"{col}_weeks_valid"] = False  # Default to False
        if weeks_present.any():
            # Weeks are present, check format (shouldn't start with + or >)
            extracted_values.loc[weeks_present, f"{col}_weeks_valid"] = ~df.loc[weeks_present, col].astype(str).str.contains(r"^\s*[\+>]", regex=True, na=False)
        
        # Days can be NA or numeric
        extracted_values.loc[non_na_mask, f"{col}_days_valid"] = True  # Default to True (NA days is valid)
        days_present = ~extracted_values[f"{col}_days"].isna() & non_na_mask
        if days_present.any():
            # If days are present, they must be numeric
            extracted_values.loc[days_present, f"{col}_days_valid"] = extracted_values.loc[days_present, f"{col}_days"].str.isnumeric()
        
        # Range weeks should be NA for validity
        extracted_values.loc[non_na_mask, f"{col}_range_weeks_valid"] = True  # Default to True (NA range is valid)
        range_present = ~extracted_values[f"{col}_range_weeks"].isna() & non_na_mask
        if range_present.any():
            # If range is present, it's invalid for maturity by date
            extracted_values.loc[range_present, f"{col}_range_weeks_valid"] = False
    
    # Interleave columns properly
    ordered_columns = []
    for base_col in ["weeks", "days", "range_weeks"]:
        ordered_columns.append(f"{col}_{base_col}")
        ordered_columns.append(f"{col}_{base_col}_valid")
    
    valid_df = pd.concat([valid_df, extracted_values[ordered_columns]], axis=1)
    
    # Set the overall validity
    valid_df[col] = pd.NA
    
    # Only evaluate overall validity for non-NA rows
    if non_na_mask.any():
        # Combine all validity checks
        weeks_valid = extracted_values.loc[non_na_mask, f"{col}_weeks_valid"]
        days_valid = extracted_values.loc[non_na_mask, f"{col}_days_valid"] 
        range_valid = extracted_values.loc[non_na_mask, f"{col}_range_weeks_valid"]
        
        # All three conditions must be True for overall validity
        valid_df.loc[non_na_mask, col] = weeks_valid & days_valid & range_valid
    
    return valid_df

# Function to validate Maturity by Assessment
def validate_maturity_by_assessment(df, valid_df, col):
    if col not in df.columns:
        return valid_df
    
    extracted_values = extract_maturity_values(df, col)
    
    extracted_values[f"{col}_weeks_valid"] = extracted_values[f"{col}_weeks"].notna()  # Allows ambiguity (+, >)
    extracted_values[f"{col}_days_valid"] = extracted_values[f"{col}_days"].isna()  # Always invalid if exists
    extracted_values[f"{col}_range_weeks_valid"] = extracted_values[f"{col}_range_weeks"].isna() | extracted_values[f"{col}_range_weeks"].str.isnumeric()  # Valid if missing or numeric

    # Interleave columns properly
    ordered_columns = []
    for base_col in ["weeks", "days", "range_weeks"]:
        ordered_columns.append(f"{col}_{base_col}")
        ordered_columns.append(f"{col}_{base_col}_valid")

    valid_df = pd.concat([valid_df, extracted_values[ordered_columns]], axis=1)
    
    return valid_df

# Function to validate Maturity by Assessment while preserving NA values
def validate_maturity_by_assessment_wo_na(df, valid_df, col):
    if col not in df.columns:
        return valid_df
    
    # Extract maturity values as before
    extracted_values = extract_maturity_values(df, col)
    
    # Initialize columns with NA
    extracted_values[f"{col}_weeks_valid"] = pd.NA
    extracted_values[f"{col}_days_valid"] = pd.NA
    extracted_values[f"{col}_range_weeks_valid"] = pd.NA
    
    # Identify non-NA rows in the original column
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        # For maturity by assessment, weeks must be present but can have ambiguity (+, >)
        weeks_present = ~extracted_values[f"{col}_weeks"].isna() & non_na_mask
        extracted_values.loc[non_na_mask, f"{col}_weeks_valid"] = False  # Default to False
        if weeks_present.any():
            # Weeks are present, always valid (unlike Maturity by Date, can have + or >)
            extracted_values.loc[weeks_present, f"{col}_weeks_valid"] = True
        
        # Days should NOT be present in maturity by assessment
        extracted_values.loc[non_na_mask, f"{col}_days_valid"] = True  # Default to True (NA days is valid)
        days_present = ~extracted_values[f"{col}_days"].isna() & non_na_mask
        if days_present.any():
            # If days are present, they're invalid
            extracted_values.loc[days_present, f"{col}_days_valid"] = False
        
        # Range weeks can be present in maturity by assessment
        extracted_values.loc[non_na_mask, f"{col}_range_weeks_valid"] = True  # Default to True (NA range is valid)
        range_present = ~extracted_values[f"{col}_range_weeks"].isna() & non_na_mask
        if range_present.any():
            # If range is present, it must be numeric
            extracted_values.loc[range_present, f"{col}_range_weeks_valid"] = extracted_values.loc[range_present, f"{col}_range_weeks"].str.isnumeric()
    
    # Interleave columns properly
    ordered_columns = []
    for base_col in ["weeks", "days", "range_weeks"]:
        ordered_columns.append(f"{col}_{base_col}")
        ordered_columns.append(f"{col}_{base_col}_valid")
    
    valid_df = pd.concat([valid_df, extracted_values[ordered_columns]], axis=1)
    
    # Set the overall validity
    valid_df[col] = pd.NA
    
    # Only evaluate overall validity for non-NA rows
    if non_na_mask.any():
        # Combine all validity checks
        weeks_valid = extracted_values.loc[non_na_mask, f"{col}_weeks_valid"]
        days_valid = extracted_values.loc[non_na_mask, f"{col}_days_valid"] 
        range_valid = extracted_values.loc[non_na_mask, f"{col}_range_weeks_valid"]
        
        # All three conditions must be True for overall validity
        valid_df.loc[non_na_mask, col] = weeks_valid & days_valid & range_valid
    
    return valid_df

def validate_parity(df, valid_df, col):
    """Validate Mother's Parity.
    Rule (G. Lomotey email 2025-07-17): any entry giving the parity as "P"/"Para" + integer, or a bare
    integer, is valid whatever follows it (abortions, deliveries, gravida). P0 is valid. An implausible
    number is invalid; we take parity 0-19 as the plausible range. A letter in place of the number is
    invalid."""
    if col not in df.columns:
        return valid_df
    
    col_values = df[col].astype(str).str.strip()
    
    # Start with all False
    valid_mask = pd.Series(False, index=df.index)
    
    # Check for patterns that indicate parity
    # 1. Simple integer 0-19
    simple_int = col_values.str.match(r"^(?:1?\d)$", na=False)
    
    # 2. Contains "Para" followed by a number (handles "Para 3", "Para1", etc.)
    contains_para = col_values.str.contains(r"[Pp]ara\s*(?:1?\d)(?!\d)", regex=True, na=False)
    
    # 3. Contains P followed by a number (handles "P1", "P3", etc.)
    contains_p = col_values.str.contains(r"P(?:1?\d)(?!\d)", regex=True, na=False)
    
    # Combine: valid if any of these patterns match
    valid_mask = simple_int | contains_para | contains_p
    
    valid_df[col] = valid_mask | df[col].isna()
    
    return valid_df

def validate_parity_wo_na(df, valid_df, col):
    """Validate Mother's Parity while preserving NA values"""
    if col not in df.columns:
        return valid_df
    
    valid_df[col] = pd.NA
    non_na_mask = ~(df[col].isna() | (df[col] == "NA"))
    
    if non_na_mask.any():
        col_values = df.loc[non_na_mask, col].astype(str).str.strip()
        
        # Same patterns as above
        simple_int = col_values.str.match(r"^(?:1?\d)$", na=False)
        contains_para = col_values.str.contains(r"[Pp]ara\s*(?:1?\d)(?!\d)", regex=True, na=False)
        contains_p = col_values.str.contains(r"P(?:1?\d)(?!\d)", regex=True, na=False)
        
        valid_mask = simple_int | contains_para | contains_p
        valid_df.loc[non_na_mask, col] = valid_mask
    
    return valid_df

def extract_parity_number(val):
    """Extract the parity number from various formats"""
    if pd.isna(val):
        return pd.NA
    
    val_str = str(val).strip()
    
    # Try different patterns to extract the number
    patterns = [
        r"^(1?\d)$",                        # Simple number: "3" (0-19)
        r"[Pp]ara\s*(1?\d)(?!\d)",            # "Para 3", "Para1"
        r"P(1?\d)(?!\d)",                     # "P1", "P3"
    ]
    
    for pattern in patterns:
        match = re.search(pattern, val_str)
        if match:
            return match.group(1)
    
    return pd.NA

# Define categorical columns and valid values
categorical_columns = {
    "Type of Record": ["EMR_Based", "Paper_Based"],
    "Month Record": ["July", "August", "September", "October", "November", "December"],
    "KBTH Born": [1, 2],
    "Sex": ["Male", "Female"],
    "Resuscitation Done": ["None", "Yes"],
    "Resuscitation Suction+O2": ["Yes", "No"],
    "Resuscitation Bag and Mask+O2": ["Yes", "No"],
    "Resuscitation Intubation": ["Yes", "No"],
    "Adm Outcome": ["Discharged", "Transferred", "Died"],  # checklist item 21 (Appendix 1) offers all three; no "Transferred" in PB.csv or EMR.csv (editor round 3 #3)
    "Insured": ["Yes", "No"],
    "ANC Attendance": ["Yes", "No"],
    "Marital Status": ["Married", "Single", "Union", "Co-habitating", "Co-habiting"],
    "ANC Steroids Given": ["Yes", "No", "Unknown"],
    "Chronic Hypertension": ["Yes", "No", "Unknown"],
    "Preeclampsia/eclampsia": ["Yes", "No", "Unknown"],
    "Gest Diabetes/DM": ["Yes", "No", "Unknown"],
    "Hep B": ["Yes", "No", "Unknown"],
    "Retro Infection": ["Yes", "No", "Unknown"],
    "Group B Strep": ["Yes", "No", "Unknown"],
    "Polyhydramnios": ["Yes", "No", "Unknown"],
    "Oligohydramnios": ["Yes", "No", "Unknown"],
    "Meconium stained Liquor": ["Yes", "No", "Unknown"],
    "Chlorioamnionitis": ["Yes", "No", "Unknown"],
    "Peripartum Fever": ["Yes", "No", "Unknown"],
    "G6PD": ["Yes", "No", "Unknown"],
    "Sickle Cell": ["Yes", "No", "Unknown"],
    "For EMR is Scanned NICU Ref Present": ["Yes", "No"]
}


# Define special categorical transformations
special_categorical_columns = {
    "Mode of Delivery": {
        "valid_values": ["SVD", "C/S", "Emergency C/S", "Elective C/S", "SVD + Assisted"],
        "transformations": {
            "SVD + Vacuum Assisted": "SVD + Assisted",
            "SVD (Vacuum)": "SVD + Assisted",
            "EM C/S": "Emergency C/S",
            "SVD Vaccuum": "SVD + Assisted",
            "Elective  C/S": "Elective C/S",
            "Vaccum Delivery": "SVD + Assisted",
            "SVD ": "SVD",
            " C/S": "C/S",
            "SVD + C/S": "C/S",
            "Emergency Hysterectomy": "Emergency C/S",
            "SVD + Vacuum": "SVD + Assisted",
            "SVD (Vaccuum)": "SVD + Assisted",
            "Assistes Vagina Delivery": "SVD + Assisted",
            "Vaccum": "SVD + Assisted",
            "Vaccum ": "SVD + Assisted"
        }
    },
    "Presentation": {
        "valid_values": ["Transverse", "Cephalic", "Breech", "Compound", "Face", "Footling Breech", "Malpresentation"],
        "transformations": {
            "Occipital": "Cephalic",
            "Face Presentation": "Face",
            "Transverse Lie": "Transverse",
            "Transverse ": "Transverse",
            "Face to Pelvis": "Face",
            "Footing Breech": "Footling Breech"
        }
    },
    "Mother's Blood Grp/Rh": {
        "valid_values": ["A+", "B+", "O+", "AB+", "A-", "B-", "O-", "AB-", "Unknown"],
        "transformations": {
            "Unkwown": "Unknown",
            "0+": "O+"
        }
    }
}

# Define numeric columns and valid units
numeric_columns_with_units = {
    "Birth Weight (Kg)": ["kg"],
    "Length (cm)": ["cm"],
    "OFC (cm)": ["cm"],
    "Apgar Score 1 min": None,  # No units, just numbers
    "Apgar Score 5 min": None,  # No units, just numbers
    "Admission Weight (Kg)": ["kg"],
    "Adm Blood Sugar (mmol/L)": ["mmol/L"],
    "Adm Temp (?C)": ["°C", "C", "celsius", "cel"],
    "Mother's Age (YRS)": ["yrs", "y", "years", "yr"]
}


def compute_validity(df):
    """
    Returns two pd.Series indexed by column:
      - validity_w_na  : percent of all cells (including actual NAs) that are valid
      - validity_wo_na : percent of non-missing cells that are valid
    Requires in scope:
      replace_logical_na, check_validity, check_validity_wo_na,
      categorical_columns, special_categorical_columns,
      numeric_columns_with_units,
      validate_dates, validate_dates_wo_na,
      validate_times, validate_times_wo_na,
      validate_maturity_by_date, validate_maturity_by_date_wo_na,
      validate_maturity_by_assessment, validate_maturity_by_assessment_wo_na
    """
    # 1) Fill real NaNs with the literal "NA", and CAST EVERYTHING TO STRING
    df2 = df.copy()
    df2 = df2.where(df2.notna(), "NA").astype(str)

    df2["KBTH Born"] = pd.to_numeric(df2["KBTH Born"], errors='coerce')

    # 2) Init boolean/NA DataFrames
    valid_w_na  = pd.DataFrame(False, index=df2.index, columns=df2.columns)
    valid_wo_na = pd.DataFrame(pd.NA,   index=df2.index, columns=df2.columns)

    # 3) Key IDs
    for col in ["Study ID","Paird ID"]:
        valid_w_na  = check_validity   (df2, valid_w_na,  col)
        valid_wo_na = check_validity_wo_na(df2, valid_wo_na, col)

    # 4) Plain categorical columns
    for col, vals in categorical_columns.items():
        valid_w_na  = check_validity   (df2, valid_w_na,  col, valid_values=vals)
        valid_wo_na = check_validity_wo_na(df2, valid_wo_na, col, valid_values=vals)

    # 5) Special categorical (with mappings)
    for col, details in special_categorical_columns.items():
        valid_w_na  = apply_special_categorical_validation    (df2, valid_w_na,  col,
                                                              details["transformations"],
                                                              details["valid_values"])
        valid_wo_na = apply_special_categorical_validation_wo_na(df2, valid_wo_na, col,
                                                              details["transformations"],
                                                              details["valid_values"])

    # 6) Numeric + units
    for col, units in numeric_columns_with_units.items():
        valid_w_na  = check_numeric_with_units   (df2, valid_w_na,  col, valid_units=units)
        valid_wo_na = check_numeric_with_units_wo_na(df2, valid_wo_na, col, valid_units=units)

    # 7) Dates & times
    for col in ["Date Arrive at NICU","Date of Adm Outcome"]:
        valid_w_na  = validate_dates   (df2, valid_w_na,  col)
        valid_wo_na = validate_dates_wo_na(df2, valid_wo_na, col)
    for col in ["Time of Birth (00:00)"]:
        valid_w_na  = validate_times   (df2, valid_w_na,  col)
        valid_wo_na = validate_times_wo_na(df2, valid_wo_na, col)

    # 7a) Mother's Parity validation
    valid_w_na  = validate_parity(df2, valid_w_na,  "Mother's Parity")
    valid_wo_na = validate_parity_wo_na(df2, valid_wo_na, "Mother's Parity")

    # 8a) Maturity by Date
    valid_w_na  = validate_maturity_by_date   (df2, valid_w_na,  "Maturity by Date")
    valid_wo_na = validate_maturity_by_date_wo_na(df2, valid_wo_na, "Maturity by Date")

    # overall “with-NA” validity for Maturity by Date
    valid_w_na["Maturity by Date"] = (
        valid_w_na["Maturity by Date_weeks_valid"]
        & valid_w_na["Maturity by Date_days_valid"]
        & valid_w_na["Maturity by Date_range_weeks_valid"]
    )

    # 8b) Maturity by Assessment
    valid_w_na  = validate_maturity_by_assessment   (df2, valid_w_na,  "Maturity by Assessment")
    valid_wo_na = validate_maturity_by_assessment_wo_na(df2, valid_wo_na, "Maturity by Assessment")

    # overall “with-NA” validity for Maturity by Assessment
    valid_w_na["Maturity by Assessment"] = (
        valid_w_na["Maturity by Assessment_weeks_valid"]
        & valid_w_na["Maturity by Assessment_days_valid"]
        & valid_w_na["Maturity by Assessment_range_weeks_valid"]
    )

    orig = df.columns

    # 9) Percentages
    validity_w_na = valid_w_na[orig].mean() * 100

    validity_wo_na = (
        valid_wo_na[orig]
        .apply(lambda s: s.dropna().astype(bool).mean() * 100 if s.dropna().size>0 else pd.NA)
    )

    validity_w_na  = validity_w_na.astype("Float64").round(2)
    validity_wo_na = validity_wo_na.astype("Float64").round(2)

    return valid_w_na, valid_wo_na, validity_w_na, validity_wo_na

# ─── Validity (with collapsed Resuscitation + DEBUG) ──────────────────────────

# 1) Compute validity for every column
pb_valid_w_na,  pb_valid_wo_na,  pb_validity_w_na,  pb_validity_wo_na  = compute_validity(pb_initial)
emr_valid_w_na, emr_valid_wo_na, emr_validity_w_na, emr_validity_wo_na = compute_validity(emr_initial)

# 2) Row-level validity for Resuscitation
valid_values = {"Yes", "No", "None"}
def compute_resus_validity(df):
    row_w_na = df[resuscitation_cols]\
        .apply(lambda r: r.dropna().isin(valid_values).all() and r.dropna().size>0, axis=1)
    present  = df[resuscitation_cols].notna().any(axis=1)
    row_wo_na = row_w_na & present
    return row_w_na, row_wo_na

pb_resus_w_na,  pb_resus_wo_na  = compute_resus_validity(pb_initial)
emr_resus_w_na, emr_resus_wo_na = compute_resus_validity(emr_initial)

# 3) DEBUG: show counts
present_pb  = pb_initial[resuscitation_cols].notna().any(axis=1)
present_emr = emr_initial[resuscitation_cols].notna().any(axis=1)

print("VALIDITY DEBUG PB")
print("  Total rows:       ", len(present_pb))
print("  Rows with data:   ", present_pb.sum())
print("  Valid rows w_NA:  ", pb_resus_w_na.sum())
print("  Valid rows wo_NA: ", pb_resus_wo_na.sum())

print("VALIDITY DEBUG EMR")
print("  Total rows:       ", len(present_emr))
print("  Rows with data:   ", present_emr.sum())
print("  Valid rows w_NA:  ", emr_resus_w_na.sum())
print("  Valid rows wo_NA: ", emr_resus_wo_na.sum())

# 4) Aggregate percentages
resus_pb_w_na_pct  = pb_resus_w_na.mean() * 100
resus_emr_w_na_pct = emr_resus_w_na.mean() * 100

# divide by only the present rows
resus_pb_wo_na_pct  = pb_resus_wo_na[present_pb].mean()  * 100 if present_pb.sum()>0  else np.nan
resus_emr_wo_na_pct = emr_resus_wo_na[present_emr].mean() * 100 if present_emr.sum()>0 else np.nan

print("VALIDITY % PB  → with-NA: {:.2f}, without-NA: {:.2f}".format(resus_pb_w_na_pct, resus_pb_wo_na_pct))
print("VALIDITY % EMR → with-NA: {:.2f}, without-NA: {:.2f}".format(resus_emr_w_na_pct, resus_emr_wo_na_pct))

# 5) Inject row-level flags into the validity DataFrames
pb_valid_w_na["Resuscitation"]  = pb_resus_w_na
emr_valid_w_na["Resuscitation"] = emr_resus_w_na
pb_valid_wo_na["Resuscitation"] = pb_resus_wo_na
emr_valid_wo_na["Resuscitation"] = emr_resus_wo_na

# 6) Replace the four old keys in the percentage Series with one “Resuscitation”
for series, pct in [
    (pb_validity_w_na,  resus_pb_w_na_pct),
    (emr_validity_w_na, resus_emr_w_na_pct),
    (pb_validity_wo_na, resus_pb_wo_na_pct),
    (emr_validity_wo_na, resus_emr_wo_na_pct),
]:
    series.drop(resuscitation_cols, errors="ignore", inplace=True)
    series.loc["Resuscitation"] = pct

# 7) Write out to CSV
pb_validity_w_na .to_csv("results/pb_validity_w_na.csv",  index=False)
emr_validity_w_na.to_csv("results/emr_validity_w_na.csv", index=False)
pb_validity_wo_na.to_csv("results/pb_validity_wo_na.csv", index=False)
emr_validity_wo_na.to_csv("results/emr_validity_wo_na.csv", index=False)

# 8) Merge into final_df and compute differences
final_df.drop(resuscitation_cols, errors="ignore", inplace=True)
final_df["Valid_PB_w_NA"]  = pb_validity_w_na
final_df["Valid_EMR_w_NA"] = emr_validity_w_na
final_df["Valid_PB_wo_NA"] = pb_validity_wo_na
final_df["Valid_EMR_wo_NA"] = emr_validity_wo_na
final_df["Valid_Difference_w_NA"]  = final_df["Valid_PB_w_NA"]  - final_df["Valid_EMR_w_NA"]
final_df["Valid_Difference_wo_NA"] = final_df["Valid_PB_wo_NA"] - final_df["Valid_EMR_wo_NA"]

# 9) Finally, re-round everything
final_df = final_df.round(2)

#################################################################################
# 
# Clean Data
#
#################################################################################

# — your existing definitions —
resuscitation_cols = [
    "Resuscitation Done",
    "Resuscitation Suction+O2",
    "Resuscitation Bag and Mask+O2",
    "Resuscitation Intubation"
]

metadata_columns = ["Study ID", "Paird ID", "Type of Record", "Month Record", "KBTH Born"]

simple_categorical_columns = [
    "Sex", "Resuscitation Done", "Resuscitation Suction+O2", 
    "Resuscitation Bag and Mask+O2", "Resuscitation Intubation",
    "Adm Outcome", "Insured", "ANC Attendance", "Marital Status",
    "ANC Steroids Given", "Chronic Hypertension", "Preeclampsia/eclampsia",
    "Gest Diabetes/DM", "Hep B", "Retro Infection", "Group B Strep",
    "Polyhydramnios", "Oligohydramnios", "Meconium stained Liquor",
    "Chlorioamnionitis", "Peripartum Fever", "G6PD", "Sickle Cell",
    "For EMR is Scanned NICU Ref Present"
]

numeric_columns = [
    "Birth Weight (Kg)", "Length (cm)", "OFC (cm)", 
    "Apgar Score 1 min", "Apgar Score 5 min", 
    "Admission Weight (Kg)", "Adm Blood Sugar (mmol/L)", 
    "Adm Temp (?C)", "Mother's Age (YRS)"
]

date_columns = ["Date Arrive at NICU", "Date of Adm Outcome"]
time_columns = ["Time of Birth (00:00)"]
maturity_columns = ["Maturity by Date", "Maturity by Assessment"]

def strip_units(col):
    cleaned = (
        col.astype(str)
           .str.replace(r"[^0-9.]", "", regex=True)
           .replace("", pd.NA)
    )
    return pd.to_numeric(cleaned, errors="coerce")

def extract_maturity_values(df, col):
    weeks = df[col].astype(str).str.extract(r"^\s*(\d{1,2})\s*weeks?", flags=re.IGNORECASE)[0]
    # days with or without '+': "40 Weeks 2D" == "40 Weeks + 2D" (JMIR round-2 ed. comment 5)
    days  = df[col].astype(str).str.extract(r"weeks?\s*\+?\s*(\d)\s*D",          flags=re.IGNORECASE)[0]
    rng   = df[col].astype(str).str.extract(r"-\s*(\d{1,2})\s*weeks?",           flags=re.IGNORECASE)[0]
    return pd.DataFrame({
        f"{col}_weeks":       weeks.replace("", pd.NA),
        f"{col}_days":        days.replace("", pd.NA),
        f"{col}_range_weeks": rng.replace("", pd.NA),
    }, index=df.index)

def clean_and_interleave(df):
   clean = pd.DataFrame(index=df.index)
   loc = 0

   for col in df.columns:
       # 1) insert the raw column
       clean.insert(loc, col, df[col])
       loc += 1

       # 2) decide what cleaning to do—and insert right after
       if col == "Mother's Parity":
           # Extract just the parity number for comparison
           cleaned = df[col].apply(extract_parity_number)
           clean.insert(loc, f"{col}_clean", cleaned)
           loc += 1
       elif col in special_categorical_columns:
           cleaned = df[col].replace(
               special_categorical_columns[col]["transformations"]
           )
           clean.insert(loc, f"{col}_clean", cleaned)
           loc += 1
       elif col in numeric_columns:
           cleaned = strip_units(df[col])
           clean.insert(loc, f"{col}_clean", cleaned)
           loc += 1
       elif col in date_columns:
           # Day-first explicitly, matching the DD/MM/YYYY validity rule. Without a format,
           # pandas infers the order from the column's first value and read the PBR
           # "Date Arrive at NICU" column month-first (JMIR round-2 ed. comments 5-6).
           parsed    = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")
           short     = pd.to_datetime(df[col], format="%d/%m/%y", errors="coerce")
           parsed    = parsed.where(parsed.notna() & (parsed.dt.year > 1900), short)
           mask      = parsed.notna()
           formatted = parsed.dt.strftime("%d/%m/%Y")
           cleaned   = pd.Series(np.where(mask, formatted, df[col]), index=df.index)
           clean.insert(loc, f"{col}_clean", cleaned)
           loc += 1
       elif col in time_columns:
           mask    = df[col].astype(str).str.match(r"^[0-2]?\d:[0-5]\d$")
           std     = df[col].astype(str).str.strip().str.lower()
           cleaned = pd.Series(np.where(mask, std, df[col]), index=df.index)
           clean.insert(loc, f"{col}_clean", cleaned)
           loc += 1
       elif col in maturity_columns:
           # composite cleaned
           parts    = extract_maturity_values(df, col)
           composite = (
               parts[f"{col}_weeks"].fillna("NA").astype(str)
             + "-" + parts[f"{col}_days"].fillna("NA").astype(str)
             + "-" + parts[f"{col}_range_weeks"].fillna("NA").astype(str)
           )
           clean.insert(loc, f"{col}_clean", composite)
           loc += 1
           # raw parts
           for suf in ["weeks", "days", "range_weeks"]:
               clean.insert(loc, f"{col}_{suf}", parts[f"{col}_{suf}"])
               loc += 1
       else:
           clean.insert(loc, f"{col}_clean", df[col])
           loc += 1

   return clean

# Usage:
pb_clean  = clean_and_interleave(pb_initial)
emr_clean = clean_and_interleave(emr_initial)

pb_clean.to_csv("results/pb_clean.csv", index=False)
emr_clean.to_csv("results/emr_clean.csv", index=False)

#################################################################################
# 
# Concordance Data
#
#################################################################################

# ─── Concordance helpers ────────────────────────────────────────────────────────
def _is_missing(s):
    return (
        s.isna()
        | s.astype(str).str.strip().str.lower().isin(["na", "nan"])
    )

def row_concordance_with_na(pb, emr):
    """
    Concordance including NA:
      - True  if both are missing
      - False if exactly one is missing
      - Otherwise True/False by exact (trimmed-string) match
    """
    # normalize to stripped strings
    pb_s, emr_s = pb.astype(str).str.strip(), emr.astype(str).str.strip()
    # determine missingness
    pb_miss  = _is_missing(pb)
    emr_miss = _is_missing(emr)

    both_missing = pb_miss & emr_miss
    one_missing  = pb_miss ^ emr_miss
    both_present = ~(pb_miss | emr_miss)

    # start with all False
    result = pd.Series(False, index=pb.index, dtype="boolean")
    # both missing ⇒ True
    result[both_missing] = True
    # both present ⇒ compare values
    eq = pb_s[both_present] == emr_s[both_present]
    result.loc[both_present] = eq

    return result

def row_concordance_without_na(pb, emr):
    pb_s, emr_s = pb.astype(str).str.strip(), emr.astype(str).str.strip()
    both_present = ~( _is_missing(pb) | _is_missing(emr) )

    result = pd.Series(pd.NA, index=pb.index)
    eq = (pb_s[both_present] == emr_s[both_present])
    result.loc[both_present] = eq
    return result

# ─── Build comparison only on cleaned columns ───────────────────────────────────
def build_clean_comparison_df(pb_clean, emr_clean):
    # find only the *_clean columns
    cleaned_cols = [c for c in pb_clean.columns if c.endswith("_clean")]

    comp = pd.DataFrame(index=pb_clean.index)
    for clean_col in cleaned_cols:
        base = clean_col[:-6]   # strip off the trailing "_clean"
        pb_series  = pb_clean [clean_col]
        emr_series = emr_clean[clean_col]

        comp.insert(len(comp.columns), f"{base}_PB_clean",                    pb_series)
        comp.insert(len(comp.columns), f"{base}_EMR_clean",                   emr_series)
        comp.insert(len(comp.columns), f"{base}_Concordance_with_NA",        row_concordance_with_na   (pb_series, emr_series))
        comp.insert(len(comp.columns), f"{base}_Concordance_without_NA",     row_concordance_without_na(pb_series, emr_series))

    return comp

# Usage:
comparison_df = build_clean_comparison_df(pb_clean, emr_clean)
comparison_df.to_csv("results/pb_emr_clean_comparison.csv", index=False)

# ─── Summarize concordance into final_df (collapsed “Resuscitation”) ───────────

# 1) Build concordance_summary for all fields except Resuscitation
fields = [col.replace("_PB_clean","") 
          for col in comparison_df.columns 
          if col.endswith("_PB_clean")]
concordance_summary = pd.DataFrame(index=fields, 
                                   columns=["Concordance_with_NA","Concordance_without_NA"])

for f in fields:
    if f == "Resuscitation":
        continue
    cw = f"{f}_Concordance_with_NA"
    cwo = f"{f}_Concordance_without_NA"
    if cw in comparison_df:
        concordance_summary.at[f,"Concordance_with_NA"]    = comparison_df[cw].mean()*100
    if cwo in comparison_df:
        concordance_summary.at[f,"Concordance_without_NA"] = comparison_df[cwo].dropna().mean()*100

concordance_summary = concordance_summary.round(2)


# 2) Compute the single Resuscitation concordance per your exact rules

pb_r, emr_r = pb_initial[resuscitation_cols], emr_initial[resuscitation_cols]

# helper: highest-level Yes index or None
# replace your old highest_yes_idx with this
def highest_yes_idx(r):
    levels = resuscitation_cols
    # scan from highest‐level down to “Done”
    for i in range(len(levels) - 1, -1, -1):
        val = r.iloc[i]
        # skip missing
        if pd.isna(val):
            continue
        # now safe to compare
        if val == "Yes":
            return i
    return None

with_na_flags = []
for idx in pb_r.index:
    p, e = pb_r.loc[idx], emr_r.loc[idx]
    p_blank, e_blank = p.isna().all(), e.isna().all()

    # Case A: both blank ⇒ concordant only in with-NA
    if p_blank and e_blank:
        with_na_flags.append(True)
        continue

    # Case B: one blank ⇒ discordant in both
    if p_blank or e_blank:
        with_na_flags.append(False)
        continue

    # Case C: if any Yes in either, compare highest-level Yes
    p_hi = highest_yes_idx(p)
    e_hi = highest_yes_idx(e)
    if p_hi is not None or e_hi is not None:
        with_na_flags.append(p_hi == e_hi)
        continue

    # Case D: no Yes anywhere ⇒ compare Resuscitation Done == "None"
    with_na_flags.append(
        (p["Resuscitation Done"] == "None") and (e["Resuscitation Done"] == "None")
    )

con_w_na = pd.Series(with_na_flags, index=pb_r.index, dtype="boolean")

# for without-NA, drop the both-blank rows
mask = ~(pb_r.isna().all(axis=1) | emr_r.isna().all(axis=1))
con_wo_na = con_w_na[mask]

pct_w_na  = round(con_w_na.mean()  * 100, 2)
pct_wo_na = round(con_wo_na.mean() * 100, 2)


# 3) Drop old and insert combined row
concordance_summary = concordance_summary.drop("Resuscitation", errors="ignore")
concordance_summary.loc["Resuscitation"] = [pct_w_na, pct_wo_na]

# 4) Merge into final_df and round
final_df = final_df.join(concordance_summary, how="left")
for col in ["Concordance_with_NA","Concordance_without_NA"]:
    final_df[col] = pd.to_numeric(final_df[col], errors="coerce")
final_df = final_df.round(2)

#################################################################################
#
# Accuracy Data (with collapsed “Resuscitation”)
#
#################################################################################

accuracy_w_na = {}
accuracy_wo_na = {}

# 1) Iterate over all fields *except* the four raw resuscitation columns
bases = [
    col[:-len("_PB_clean")]
    for col in comparison_df.columns
    if col.endswith("_PB_clean")
      and col[:-len("_PB_clean")] not in resuscitation_cols
]

for base in bases:
    # presence mask
    present    = emr_clean[f"{base}_clean"].notna()
    # validity mask
    valid      = emr_valid_w_na[base].astype("boolean")
    # concordance masks
    conc_w_na  = comparison_df[f"{base}_Concordance_with_NA"].astype("boolean")
    conc_wo_na = comparison_df[f"{base}_Concordance_without_NA"].astype("boolean")

    # — With NA
    accuracy_w_na[base] = round((present & valid & conc_w_na).mean() * 100, 2)

    # — Without NA (only where PB has a cleaned value)
    mask = present & pb_clean[f"{base}_clean"].notna()
    if mask.any():
        accuracy_wo_na[base] = round((present[mask] & valid[mask] & conc_wo_na[mask]).mean() * 100, 2)
    else:
        accuracy_wo_na[base] = np.nan

# 2) Now compute the *composite* Resuscitation accuracy
# row‐level masks
resus_present    = emr_initial[resuscitation_cols].notna().any(axis=1)
resus_valid_w_na = emr_valid_w_na["Resuscitation"].astype("boolean")
resus_valid_wo_na= emr_valid_wo_na["Resuscitation"].astype("boolean")

# from our concordance block
# con_w_na  = pd.Series([...], dtype="boolean")
# con_wo_na = con_w_na[mask]  (with same mask as above)
# Make sure to reindex con_wo_na to full index for alignment:
con_wo_full = con_wo_na.reindex(resus_present.index, fill_value=False)

# aggregate
accuracy_w_na["Resuscitation"]  = round((resus_present & resus_valid_w_na & con_w_na).mean() * 100, 2)
numer = (resus_present & resus_valid_wo_na & con_wo_full).sum()
denom = resus_present.sum()
accuracy_wo_na["Resuscitation"] = round(numer/denom * 100, 2)

# 3) Drop the four old keys and build Series
acc_w_na_ser  = pd.Series(accuracy_w_na).drop(resuscitation_cols, errors="ignore")
acc_wo_na_ser = pd.Series(accuracy_wo_na).drop(resuscitation_cols, errors="ignore")

# 4) Merge into final_df
final_df["Accuracy_w_NA"]  = acc_w_na_ser
final_df["Accuracy_wo_NA"] = acc_wo_na_ser

# 5) Re-round to two decimals
final_df = final_df.round(2)


#################################################################################
# 
# Finalize Data
#
#################################################################################

# ############################################################################
# # ADD P-VALUE & CI
# ############################################################################

def compute_paired_pval_ci(df_pb, df_emr, col, measure="completeness"):
    """
    Computes the paired difference in proportions for a given column (col)
    between Paper-based (df_pb) and EMR (df_emr). Returns (mean_diff, ci_lower, ci_upper, p_value).
    """
    if col not in df_pb.columns or col not in df_emr.columns:
        return (np.nan, np.nan, np.nan, np.nan)

    if measure == "completeness":
        # 1 if not NaN, else 0
        pb_vec = df_pb[col].notna().astype(int)
        emr_vec = df_emr[col].notna().astype(int)

    elif measure == "validity_w_na":
        # Already a boolean in pb_valid_w_na/emr_valid_w_na → cast to int
        pb_vec = df_pb[col].astype(bool).astype(int)
        emr_vec = df_emr[col].astype(bool).astype(int)

    elif measure == "validity_wo_NA":
        # Exclude rows where pb_valid_wo_na or emr_valid_wo_na is NA
        pb_series = df_pb[col]
        emr_series = df_emr[col]

        # Only keep rows where *both* are non-NA
        mask = pb_series.notna() & emr_series.notna()
        pb_vec = pb_series[mask].astype(bool).astype(int)
        emr_vec = emr_series[mask].astype(bool).astype(int)

    else:
        raise ValueError("Unknown measure type")

    # If fewer than 2 data points, can't do a paired test
    if len(pb_vec) < 2:
        return (np.nan, np.nan, np.nan, np.nan)

    # Differences in 0/1 space
    diff_vals = pb_vec - emr_vec
    # Mean difference (as percentage points)
    mean_diff = diff_vals.mean() * 100
    # Standard deviation in difference (percentage points)
    sd_diff = diff_vals.std(ddof=1) * 100
    se_diff = sd_diff / np.sqrt(len(diff_vals))

    # 95% CI using t-distribution
    t_crit = stats.t.ppf(0.975, df=len(diff_vals) - 1)
    ci_lower = mean_diff - t_crit * se_diff
    ci_upper = mean_diff + t_crit * se_diff

    # Paired t-test
    _, p_value = stats.ttest_rel(pb_vec, emr_vec)

    return (mean_diff, ci_lower, ci_upper, p_value)


# ─── 1) P‐value & CI FOR COMPLETENESS DIFFERENCE ──────────────────────────────
# find insertion point
comp_loc = final_df.columns.get_loc("Completeness_Difference") + 1
# insert empty columns
final_df.insert(comp_loc,   "p_value_completeness",   np.nan)
final_df.insert(comp_loc+1, "ci_lower_completeness",  np.nan)
final_df.insert(comp_loc+2, "ci_upper_completeness",  np.nan)

# fill them
for fld in final_df.index:
    # returns (mean_diff, ci_low, ci_high, p_val)
    _, ci_low, ci_high, p_val = compute_paired_pval_ci(
        pb_initial, emr_initial, fld, measure="completeness"
    )
    final_df.loc[fld, "p_value_completeness"]   = p_val
    final_df.loc[fld, "ci_lower_completeness"]  = ci_low
    final_df.loc[fld, "ci_upper_completeness"]  = ci_high


# ─── 2) P‐value & CI FOR VALIDITY (with NA) ────────────────────────────────────
val_w_loc = final_df.columns.get_loc("Valid_Difference_w_NA") + 1
final_df.insert(val_w_loc,   "p_value_validity_w_NA",   np.nan)
final_df.insert(val_w_loc+1, "ci_lower_validity_w_NA",  np.nan)
final_df.insert(val_w_loc+2, "ci_upper_validity_w_NA",  np.nan)

for fld in final_df.index:
    _, ci_low, ci_high, p_val = compute_paired_pval_ci(
        pb_valid_w_na, emr_valid_w_na, fld, measure="validity_w_na"
    )
    final_df.loc[fld, "p_value_validity_w_NA"]  = p_val
    final_df.loc[fld, "ci_lower_validity_w_NA"] = ci_low
    final_df.loc[fld, "ci_upper_validity_w_NA"] = ci_high


# ─── 3) P‐value & CI FOR VALIDITY (without NA) ─────────────────────────────────
val_wo_loc = final_df.columns.get_loc("Valid_Difference_wo_NA") + 1
final_df.insert(val_wo_loc,   "p_value_validity_wo_NA",   np.nan)
final_df.insert(val_wo_loc+1, "ci_lower_validity_wo_NA",  np.nan)
final_df.insert(val_wo_loc+2, "ci_upper_validity_wo_NA",  np.nan)

for fld in final_df.index:
    _, ci_low, ci_high, p_val = compute_paired_pval_ci(
        pb_valid_wo_na, emr_valid_wo_na, fld, measure="validity_wo_NA"
    )
    final_df.loc[fld, "p_value_validity_wo_NA"]  = p_val
    final_df.loc[fld, "ci_lower_validity_wo_NA"] = ci_low
    final_df.loc[fld, "ci_upper_validity_wo_NA"] = ci_high

final_df = final_df.round(2)

# ─── 3) (Optionally) write it out ───────────────────────────────────────────────
final_df.to_csv("results/final_results.csv")


##########################################################################################################
##########################################################################################################
#               Actual Statistics Not Just Cleaning
##########################################################################################################
##########################################################################################################

# ======================================================================
# STEP 1: Define the variable lists by category
# ======================================================================

# (A) Neonatal Information from Referral site
neonatal_data = [
    "Time of Birth (00:00)",
    "Sex",
    "Birth Weight (Kg)",
    "Maturity by Date",
    "Maturity by Assessment",
    "Length (cm)",
    "OFC (cm)"
]

# (B) Neonatal Information generated at NICU
admission_data = [
    "Date Arrive at NICU",
    "Admission Weight (Kg)",
    "Adm Blood Sugar (mmol/L)",
    "Adm Temp (?C)",
    "Adm Outcome",
    "Date of Adm Outcome",
    "Insured"
]

# (C) Maternal Information from Referral site
maternal_data = [
    "Mother's Age (YRS)",
    "Mother's Parity",
    "ANC Attendance",
    "Marital Status",
    "ANC Steroids Given"
]

# (D) Delivery data
delivery_data = [
    "Mode of Delivery",
    "Presentation",
    "Apgar Score 1 min",
    "Apgar Score 5 min",
    "Resuscitation"
]

# ======================================================================
# STEP 2: Define a function to compute summary statistics per variable
# ======================================================================

def compute_summary_table(var_list, data_pb, data_emr, measure='completeness'):
    """
    Compute summary statistics for a list of variables.
    
    Parameters:
      var_list: list of variable names (strings)
      data_pb: DataFrame for Paper-based data (binary: 1 if present/valid, 0 if not)
      data_emr: DataFrame for EMR data (binary: 1 if present/valid, 0 if not)
      measure: 'completeness' or 'validity'
      
    Returns:
      A DataFrame with the following columns:
         - Variable
         - Average % (PB)
         - Average % (EMR)
         - Difference (PB-EMR) %
         - 95% CI (of the paired difference)
         - p-value (paired t-test)
         - Better (which source is higher when significant)
    """
    summary_list = []
    n_total = len(data_pb)
    
    for var in var_list:
        # Check that the variable exists in both dataframes
        if var in data_pb.columns and var in data_emr.columns:
            # Create a binary vector: 1 if the value is present (or True), else 0.
            # (For completeness, we check notna(); for validity, we assume the column is boolean.)
            if measure == 'completeness':
                vec_pb = data_pb[var].notna().astype(int)
                vec_emr = data_emr[var].notna().astype(int)
            elif measure == 'validity':
                # For validity, we assume data_pb and data_emr are your pb_valid_w_na and emr_valid_w_na DataFrames.
                # (If these columns are not boolean, you might need to convert them.)
                vec_pb = data_pb[var].astype(bool).astype(int)
                vec_emr = data_emr[var].astype(bool).astype(int)
            else:
                raise ValueError("measure must be 'completeness' or 'validity'")

            # Calculate the mean percentage for each source
            mean_pb = vec_pb.mean() * 100
            mean_emr = vec_emr.mean() * 100
            diff = mean_pb - mean_emr

            # Compute the paired differences for each row (in percentage points)
            diff_vals = (vec_pb - vec_emr) * 100  # each difference is in percentage points
            mean_diff = diff_vals.mean()
            sd_diff = diff_vals.std(ddof=1)
            se_diff = sd_diff / np.sqrt(n_total)
            
            # 95% CI using the t-distribution
            t_crit = stats.t.ppf(0.975, df=n_total-1)
            ci_lower = mean_diff - t_crit * se_diff
            ci_upper = mean_diff + t_crit * se_diff

            # Paired t-test on the binary values (0/1)
            t_stat, p_value = stats.ttest_rel(vec_pb, vec_emr)

            # Determine which source is better if statistically significant
            if p_value < 0.05:
                if diff > 0:
                    better = "Paper-based"
                elif diff < 0:
                    better = "EMR"
                else:
                    better = "No difference"
            else:
                better = "No difference"

            summary_list.append({
                "Variable": var,
                "Average % (PB)": round(mean_pb, 2),
                "Average % (EMR)": round(mean_emr, 2),
                "Difference (PB-EMR) %": round(diff, 2),
                "95% CI": f"[{round(ci_lower, 2)}, {round(ci_upper, 2)}]",
                "p-value": "<0.001" if p_value < 0.001 else round(p_value, 3),
                "Paper-based vs EMR": better
            })
        else:
            summary_list.append({
                "Variable": var,
                "Average % (PB)": np.nan,
                "Average % (EMR)": np.nan,
                "Difference (PB-EMR) %": np.nan,
                "95% CI": np.nan,
                "p-value": np.nan,
                "Paper-based vs EMR": np.nan
            })

    return pd.DataFrame(summary_list)

# ======================================================================
# STEP 3: Prepare binary DataFrames for completeness and validity
# ======================================================================

# For completeness, we can simply use pb and emr because we already have the original data.
# (We use .notna() to check whether a cell is present.)

# For validity, we assume you already have pb_valid_w_na and emr_valid_w_na computed
# (They should have boolean values indicating whether each cell passed your validity criteria.)

# (If you have not already defined pb_valid_w_na and emr_valid_w_na as binary DataFrames,
#  you can convert them by doing: pb_valid_w_na_binary = pb_valid_w_na.astype(int) and similarly for emr_valid_w_na.)

# ======================================================================
# STEP 4: Compute summary tables for each category
# ======================================================================

# --- For Completeness ---

# Neonatal Information from Referral site (completeness)
table_neonatal_data_compl = compute_summary_table(neonatal_data, pb_initial, emr_initial, measure='completeness')

# Neonatal Information generated at NICU (completeness)
table_admission_data_compl = compute_summary_table(admission_data, pb_initial, emr_initial, measure='completeness')

# Maternal Information from Referral site (completeness)
table_maternal_data_compl = compute_summary_table(maternal_data, pb_initial, emr_initial, measure='completeness')

# Delivery details (completeness)
table_delivery_data_compl = compute_summary_table(delivery_data, pb_initial, emr_initial, measure='completeness')

# --- For Validity ---
# (Here we use pb_valid_w_na and emr_valid_w_na instead of pb and emr.)
table_neonatal_data_valid = compute_summary_table(neonatal_data, pb_valid_w_na, emr_valid_w_na, measure='validity')
table_admission_data_valid     = compute_summary_table(admission_data, pb_valid_w_na, emr_valid_w_na, measure='validity')
table_maternal_data_valid = compute_summary_table(maternal_data, pb_valid_w_na, emr_valid_w_na, measure='validity')
table_delivery_data_valid  = compute_summary_table(delivery_data, pb_valid_w_na, emr_valid_w_na, measure='validity')

# ======================================================================
# STEP 5: (Optional) Combine or export the results
# ======================================================================

# For example, to view the neonatal data completeness table:
print("Neonatal Information - Completeness")
print(table_neonatal_data_compl)

print("\nNeonatal Information - Validity")
print(table_neonatal_data_valid)

# You might also write these tables to CSV files:
table_neonatal_data_compl.to_csv("results/neonatal_data_completeness.csv", index=False)
table_admission_data_compl.to_csv("results/admission_data_completeness.csv", index=False)
table_maternal_data_compl.to_csv("results/maternal_data_completeness.csv", index=False)
table_delivery_data_compl.to_csv("results/delivery_data_completeness.csv", index=False)

table_neonatal_data_valid.to_csv("results/neonatal_data_validity.csv", index=False)
table_admission_data_valid.to_csv("results/admission_data_validity.csv", index=False)
table_maternal_data_valid.to_csv("results/maternal_data_validity.csv", index=False)
table_delivery_data_valid.to_csv("results/delivery_data_validity.csv", index=False)

# maternal_data -> Maternal Data
# with missing values and without missing values

# ======================================================================
# STEP 6: Compute Overall Average Completeness (Paper-based vs EMR)
# ======================================================================

# Combine all completeness tables
all_completeness = pd.concat([
    table_neonatal_data_compl,
    table_admission_data_compl,
    table_maternal_data_compl,
    table_delivery_data_compl
], ignore_index=True)

# Compute overall averages
overall_avg_pb = all_completeness["Average % (PB)"].mean()
overall_avg_emr = all_completeness["Average % (EMR)"].mean()

print(f"\nOverall Average Completeness:")
print(f"  Paper-based: {overall_avg_pb:.2f}%")
print(f"  EMR:         {overall_avg_emr:.2f}%")
print(f"  Difference:  {overall_avg_pb - overall_avg_emr:.2f}%")