# Data dictionary

Each record describes an insured person for a reporting period. The preprocessing notebook selects 27 predictors before encoding.

| Field | Role |
| --- | --- |
| ID, ID_policy, ID_insured | Record, policy and insured keys used in audits |
| period | Reporting year used to split observations |
| premium | Positive target in original premium units |
| log_premium | Natural logarithm of the target used for training |
| age, gender | Insured characteristics |
| seniority_insured, seniority_policy | Insured and policy tenure |
| type_policy, type_policy_dg, type_product | Policy and product classifications |
| reimbursement, distribution_channel | Coverage and sales channel attributes |
| exposure_time | Duration of exposure within the period |
| n_insured_pc, n_insured_mun, n_insured_prov | Insured counts by postal area, municipality and province |
| cost_claims_year, n_medical_services | Annual claims cost and number of services |
| IICIMUN, IICIPROV | Municipal and provincial indicators |
| C_H, C_GI, C_II, C_IE_P, C_IE_S, C_IE_T, C_GE_P, C_GE_S, C_GE_T, C_C | Coded contextual variables retained under their source names |

The pipeline excludes identifiers, lapse fields and contract dates from the predictor list. Consult the original variable descriptions for code definitions and units.
