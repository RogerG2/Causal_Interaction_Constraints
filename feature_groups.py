FEATURE_GROUPS = {
    "E1": [["sea_state_dynamic_crest_trough_correlation"]],
    # Below are de X var of the best performing model
    "E18": [
        ["sea_state_dynamic_crest_trough_correlation"],
        [
            "sea_state_dynamic_steepness",
            "sea_state_dynamic_peak_relative_depth_log10",
            "sea_state_dynamic_bandwidth_peakedness",
            "direction_dominant_spread",
        ],
    ],
    "E24": [
        [
            "sea_state_dynamic_crest_trough_correlation",
            "sea_state_dynamic_steepness",
            "sea_state_dynamic_peak_relative_depth_log10",
            "direction_dominant_spread",
            "sea_state_dynamic_bandwidth_peakedness",
            "sea_state_dynamic_rel_energy_in_frequency_interval_4",
            "sea_state_dynamic_significant_wave_height_spectral",
            "sea_state_dynamic_mean_period_spectral",
            "sea_state_dynamic_kurtosis",
            "sea_state_dynamic_skewness",
            "sea_state_dynamic_peak_wavelength",
        ]
    ],
    "DAG_ICM": [
        ["sea_state_dynamic_crest_trough_correlation"],
        ["sea_state_dynamic_rel_energy_in_frequency_interval_4"],
        [
            "sea_state_dynamic_steepness",
            "direction_dominant_spread",
            "sea_state_dynamic_bandwidth_narrowness",
            "sea_state_dynamic_bandwidth_peakedness",
        ],
        ["sea_state_dynamic_peak_relative_depth_log10"],
        ["sea_state_dynamic_steepness", "direction_dominant_spread"],
    ],
    "UNCONSTRAINED_DAG_ICM": [
        [
            "sea_state_dynamic_crest_trough_correlation",
            "sea_state_dynamic_rel_energy_in_frequency_interval_4",
            "sea_state_dynamic_steepness",
            "direction_dominant_spread",
            "sea_state_dynamic_bandwidth_narrowness",
            "sea_state_dynamic_bandwidth_peakedness",
            "sea_state_dynamic_peak_relative_depth_log10",
        ]
    ],
    "UNCONSTRAINED_E18": [
        [
            "sea_state_dynamic_crest_trough_correlation",
            "sea_state_dynamic_steepness",
            "sea_state_dynamic_peak_relative_depth_log10",
            "sea_state_dynamic_bandwidth_peakedness",
            "direction_dominant_spread",
        ]
    ],
    "UNCONSTRAINED": [
        [
            "sea_state_dynamic_significant_wave_height_spectral",
            "sea_state_dynamic_mean_period_spectral",
            "sea_state_dynamic_peak_relative_depth_log10",
            "sea_state_dynamic_peak_relative_depth",
            "sea_state_dynamic_steepness",
            "sea_state_dynamic_steepness_mean",
            "sea_state_dynamic_crest_trough_correlation",
            "direction_dominant_spread",
            "sea_state_dynamic_benjamin_feir_index_peakedness",
            "sea_state_dynamic_peak_ursell_number_log10",
            "sea_state_dynamic_rel_energy_in_frequency_interval_4",
            "sea_state_dynamic_bandwidth_peakedness",
            "sea_state_dynamic_bandwidth_narrowness",
            "sea_state_dynamic_kurtosis",
            "sea_state_dynamic_skewness",
            "sea_state_dynamic_peak_wavelength",
            "direction_directionality_index",
            "direction_directionality_index_log10",
        ]
    ],
}
