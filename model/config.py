"""Input layout and Legendre order of the two pressure operators."""
import numpy as np

NP_DTYPE = np.float64
TF_DTYPE = "float64"
ABS4_P_AMB = 101_325.0
MCPORT_PARAM_KEYS = (
    "K_pedal", "k_MC", "c_MC", "F_Coul", "A_MC",
    "beta_MC",
    "C_port",        # port flow coef into downstream [m³/(s·Pa^0.5)]
)
MCPORT_PARAM_DIM = len(MCPORT_PARAM_KEYS)
MCPORT_LOG_SAMPLE = frozenset({"beta_MC", "C_port"})
WCPORT_PARAM_KEYS = (
    "C_in_f",  "C_in_r",  "C_out_f", "C_out_r",
    "A_WC_f",  "A_WC_r",  "beta_WC",
    "K_tau_f", "K_tau_r",
)
WCPORT_PARAM_DIM = len(WCPORT_PARAM_KEYS)
WCPORT_LOG_SAMPLE = frozenset({
    "beta_WC", "C_in_f", "C_in_r", "C_out_f", "C_out_r",
})
MCPORT_EXT_DIM = 10
MCPORT_N_HEADS = 2
MCPORT_MAX_ORDER_MECH = 8
WCPORT_EXT_DIM = 15
WCPORT_N_HEADS = 4
WCPORT_MAX_ORDER_PRES = 8
