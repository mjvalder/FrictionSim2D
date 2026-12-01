# Plot schema

The fields of a plot document, for `postprocess plot`. How plot documents are written,
with worked examples, is in [postprocessing.md](../guides/postprocessing.md#plot-documents).

Unknown keys are **errors**, not ignored. `postprocess plot --validate` checks a document
without rendering it, and `postprocess plot --schema` regenerates the tables below
straight from the models, so this page cannot drift from what the CLI validates
against.

## Document

| field | type | meaning |
|---|---|---|
| `data_dirs` | `List[str]` | Directories holding outputs/, aiida://dataset/<name> or aiida://analysis/<name>/<dataset> URIs |
| `labels` | `List[str]` | One per data_dir |
| `dataset_display_labels` | `Dict[str, str]` |  |
| `series_color_map` | `Dict[str, Optional[str]]` |  |
| `comment` | `Optional[str]` | Documentation only |
| `plots` | `List[Annotated[Union[frictionsim2d.postprocessing.plot_config.SummaryPlot, frictionsim2d.postprocessing.plot_config.TimeseriesPlot, frictionsim2d.postprocessing.plot_config.StickSlipPlot, frictionsim2d.postprocessing.plot_config.ScatterComparisonPlot, frictionsim2d.postprocessing.plot_config.RankFrictionPlot, frictionsim2d.postprocessing.plot_config.CorrelationPlot, frictionsim2d.postprocessing.plot_config.CofHistogramPlot, frictionsim2d.postprocessing.plot_config.StickslipPeriodHistogramPlot, frictionsim2d.postprocessing.plot_config.ContactCofScatterPlot, frictionsim2d.postprocessing.plot_config.SheetProfilePlot, frictionsim2d.postprocessing.plot_config.IntegrityPanelPlot], FieldInfo(annotation=NoneType, required=True, discriminator='plot_type')]]` |  |

## `summary`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['summary']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` |  |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `add_linear_fit` | `Optional[bool]` |  |
| `axes_margins_in` | `Optional[Dict[Literal['left', 'right', 'bottom'], float]]` | Space (in) between that side of the axes and the image edge, so panels line up; never clips |
| `append_slope_to_legend` | `Optional[bool]` |  |
| `clip_fit_to_data` | `Optional[bool]` |  |
| `extend_fit_to_origin` | `Optional[bool]` |  |
| `external_series` | `Optional[List[frictionsim2d.postprocessing.plot_config.ExternalSeries]]` |  |
| `external_outline_width` | `Optional[float]` |  |
| `fit_constraint` | `Optional[Literal['first_point', 'origin', 'none']]` |  |
| `fit_only` | `Optional[bool]` |  |
| `fit_x_range` | `Optional[List[float]]` |  |
| `label_prefix` | `Optional[str]` |  |
| `label_suffix` | `Optional[str]` |  |
| `legend_figure_size` | `Optional[List[float]]` |  |
| `legend_filename` | `Optional[str]` |  |
| `legend_separate_png` | `Optional[bool]` |  |
| `marker_by_potential_type` | `Optional[bool]` |  |
| `plot_by` | `Optional[str]` |  |
| `plot_style` | `Optional[str]` |  |
| `potential_markers` | `Optional[Dict[str, str]]` |  |
| `shift_external_series_to_origin` | `Optional[bool]` |  |
| `shift_series_to_origin` | `Optional[bool]` |  |
| `show_dataset_in_legend` | `Optional[bool]` |  |
| `show_error_bands` | `Optional[bool]` |  |
| `slope_decimals` | `Optional[int]` |  |
| `slope_fit_constraint` | `Optional[Literal['first_point', 'origin', 'none']]` |  |
| `slope_label` | `Optional[str]` |  |
| `use_visible_xrange_for_fit` | `Optional[bool]` |  |

## `timeseries`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['timeseries']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `plot_all_forces` | `Optional[bool]` |  |
| `primary_line_alpha` | `Optional[float]` |  |
| `primary_line_style` | `Optional[str]` |  |
| `primary_line_width` | `Optional[float]` |  |
| `run_label_mode` | `Optional[str]` |  |
| `secondary_dash_pattern` | `Optional[List[float]]` |  |
| `secondary_line_alpha` | `Optional[float]` |  |
| `secondary_line_style` | `Optional[str]` |  |
| `secondary_line_width` | `Optional[float]` |  |
| `secondary_y_axis` | `Optional[str]` |  |
| `secondary_y_label` | `Optional[str]` |  |
| `secondary_y_scale` | `Optional[float]` |  |
| `shift_time_to_zero` | `Optional[bool]` |  |
| `time_scale` | `Optional[float]` |  |
| `time_unit` | `Optional[str]` |  |
| `use_run_labels` | `Optional[bool]` |  |

## `stick_slip_analysis`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['stick_slip_analysis']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `shift_time_to_zero` | `Optional[bool]` | Start the time axis at 0 (default) or keep the LAMMPS clock |
| `apply_hann_window` | `Optional[bool]` |  |
| `bottom_ylabel` | `Optional[str]` |  |
| `displacement_axis` | `Optional[str]` |  |
| `displacement_scale` | `Optional[float]` |  |
| `displacement_unit` | `Optional[str]` |  |
| `display_periods` | `Optional[float]` |  |
| `display_time_start` | `Optional[float]` |  |
| `display_time_window` | `Optional[List[float]]` |  |
| `extrema_min_distance_points` | `Optional[int]` |  |
| `extrema_min_prominence` | `Optional[float]` |  |
| `extrema_smooth_window` | `Optional[int]` |  |
| `extrema_use_prominence` | `Optional[bool]` |  |
| `fft_peak_min_distance_points` | `Optional[int]` |  |
| `fft_peak_min_prominence` | `Optional[float]` |  |
| `fft_peak_rank` | `Optional[int]` |  |
| `fft_peaks_to_report` | `Optional[int]` |  |
| `freq_max` | `Optional[float]` |  |
| `freq_min` | `Optional[float]` |  |
| `freq_plot_max` | `Optional[float]` |  |
| `freq_plot_min` | `Optional[float]` |  |
| `freq_xlabel` | `Optional[str]` |  |
| `max_intervals_to_draw` | `Optional[int]` |  |
| `results_filename` | `Optional[str]` |  |
| `run_index` | `Optional[int]` |  |
| `secondary_y_axis` | `Optional[str]` |  |
| `secondary_y_scale` | `Optional[float]` |  |
| `show_peak_trough_intervals` | `Optional[bool]` |  |
| `single_panel_figure_size` | `Optional[List[float]]` |  |
| `smooth_for_extrema` | `Optional[bool]` |  |
| `spectrum_filename` | `Optional[str]` |  |
| `time_scale` | `Optional[float]` |  |
| `time_unit` | `Optional[str]` |  |
| `top_ylabel` | `Optional[str]` |  |

## `scatter_comparison`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['scatter_comparison']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `add_linear_fit` | `Optional[bool]` |  |
| `color_by_material_class` | `Optional[bool]` |  |
| `iterative_outlier_removal` | `Optional[bool]` |  |
| `point_label_fontsize` | `Optional[float]` |  |
| `show_error_bars` | `Optional[bool]` |  |
| `show_identity_line` | `Optional[bool]` |  |
| `show_point_labels` | `Optional[bool]` |  |
| `show_r_squared` | `Optional[bool]` |  |
| `x_source` | `Optional[frictionsim2d.postprocessing.plot_config.SourceSpec]` |  |
| `y_source` | `Optional[frictionsim2d.postprocessing.plot_config.SourceSpec]` |  |

## `rank_friction`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['rank_friction']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `aggregate_over_force_range` | `Optional[bool]` |  |
| `fit_x_range` | `Optional[List[float]]` |  |
| `force_range` | `Optional[List[float]]` |  |
| `rank_by` | `Optional[str]` |  |
| `rank_order` | `Optional[Literal['ascending', 'descending']]` |  |

## `correlation`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['correlation']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `correlate_by` | `Optional[Literal['size', 'force', 'pairwise']]` |  |
| `correlation_force` | `Optional[float]` |  |
| `filename_prefix` | `Optional[str]` |  |
| `sizes_to_compare` | `Optional[List[str]]` |  |

## `cof_histogram`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['cof_histogram']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `annotate_bars` | `Optional[bool]` |  |
| `bar_width` | `Optional[float]` |  |
| `external_series` | `Optional[List[frictionsim2d.postprocessing.plot_config.ExternalSeries]]` |  |
| `fit_x_range` | `Optional[List[float]]` |  |
| `slope_decimals` | `Optional[int]` |  |
| `slope_fit_constraint` | `Optional[Literal['first_point', 'origin', 'none']]` |  |
| `x_label_rotation` | `Optional[int]` |  |
| `external_outline_width` | `Optional[float]` | Ring width (pt) of a hollow external-series bar (default 10) |
| `show_adhesion_pairs` | `Optional[bool]` | Two bars per series: mean LF/NF (with adhesion) and the slope |
| `ratio_x_range` | `Optional[List[float]]` | Load window of the mean LF/NF (default: the fit window) |
| `with_adhesion_label` | `Optional[str]` |  |
| `without_adhesion_label` | `Optional[str]` |  |
| `without_adhesion_legend_first` | `Optional[bool]` |  |
| `no_adhesion_hatch` | `Optional[str]` | Hatch of the slope bar (default '///') |

## `stickslip_period_histogram`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['stickslip_period_histogram']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `loads` | `Optional[List[float]]` | Loads (nN), one colour each |
| `load_colors` | `Optional[List[str]]` |  |
| `line_width` | `Optional[float]` |  |
| `stickslip_file` | `Optional[frictionsim2d.postprocessing.plot_config.TableSource]` | material, load_nN (or force), lf_period_A, a_x_A, lf_period_clear |
| `ranking_file` | `Optional[frictionsim2d.postprocessing.plot_config.TableSource]` | material, eligible |
| `bins_arange` | `Optional[List[float]]` | [start, stop, step] |
| `reference_line` | `Optional[float]` | x of the dashed line; null for none |

## `contact_cof_scatter`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['contact_cof_scatter']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `loads` | `Optional[List[float]]` | Loads (nN), one colour each |
| `load_colors` | `Optional[List[str]]` |  |
| `line_width` | `Optional[float]` |  |
| `contact_file` | `Optional[frictionsim2d.postprocessing.plot_config.TableSource]` | material, load_nN (or force), state, <x_column> |
| `ranking_file` | `Optional[frictionsim2d.postprocessing.plot_config.TableSource]` | material, eligible, cof_<L>nN |
| `x_column` | `Optional[str]` | Contact column on x (required) |
| `state` | `Optional[str]` | 'load' (default) or 'final' |
| `marker_scale` | `Optional[float]` | times markers.size**2 (0.8) |
| `alpha` | `Optional[float]` |  |
| `y_scale` | `Optional[Literal['log', 'linear']]` |  |
| `y_ticks` | `Optional[List[float]]` |  |

## `sheet_profile`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['sheet_profile']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `loads` | `Optional[List[float]]` | Loads (nN), one colour each |
| `load_colors` | `Optional[List[str]]` |  |
| `line_width` | `Optional[float]` |  |
| `dataset` | `Optional[str]` | Stored dataset holding the run |
| `material` | `Optional[str]` | Material in the dataset |
| `layer` | `Optional[int]` | Layers (default 2) |
| `tip_types` | `Optional[List[int]]` |  |
| `tip_apex_depth` | `Optional[float]` |  |
| `far_field_radius` | `Optional[float]` |  |
| `sublayer_dz` | `Optional[float]` |  |
| `radial_bins_arange` | `Optional[List[float]]` | [start, stop, step] |
| `top_label` | `Optional[str]` |  |
| `bottom_label` | `Optional[str]` |  |

## `integrity_panel`

| field | type | meaning |
|---|---|---|
| `plot_type` | `Literal['integrity_panel']` |  |
| `source` | `Optional[str]` | Documentation only: the config or script this plot was first made with |
| `filename` | `Optional[str]` |  |
| `title` | `Optional[str]` |  |
| `datasets` | `Optional[List[str]]` |  |
| `use_dataset_colors` | `Optional[bool]` |  |
| `x_axis` | `Optional[str]` |  |
| `y_axis` | `Optional[str]` |  |
| `x_label` | `Optional[str]` | Overrides label_for() |
| `y_label` | `Optional[str]` | Overrides label_for() |
| `x_limits` | `Optional[List[Optional[float]]]` |  |
| `y_limits` | `Optional[List[Optional[float]]]` |  |
| `legend_location` | `Optional[str]` |  |
| `legend_outside` | `Union[bool, Literal['left', 'top']]` | True: right of the axes; 'left' or 'top' for those sides |
| `legend_top_align` | `Optional[Literal['right']]` | With legend_outside='top': right-align instead of centring |
| `legend_ncol` | `Optional[int]` | Columns of a 'top' legend (default 5) |
| `legend_outside_left_anchor` | `Optional[float]` | x anchor of a 'left' legend in axes units (default -0.16) |
| `legend_order` | `Optional[List[str]]` | These labels first, in this order; the rest keep theirs |
| `figure_size` | `Optional[List[float]]` |  |
| `filter_size` | `Optional[str]` |  |
| `filter_layer` | `Optional[int]` |  |
| `filter_speed` | `Optional[float]` |  |
| `filter_tip_radius` | `Optional[float]` |  |
| `filter_materials` | `Optional[List[str]]` |  |
| `filter_forces` | `Optional[List[float]]` |  |
| `filter_pressures` | `Optional[List[float]]` |  |
| `pressures` | `Optional[List[float]]` |  |
| `angle` | `Optional[float]` |  |
| `force` | `Optional[float]` |  |
| `filter_force_range` | `Optional[List[float]]` |  |
| `filter_nf_range` | `Optional[List[float]]` |  |
| `lf_source` | `Optional[Literal['as_was', 'sx_sy', 'fx_fy']]` |  |
| `family` | `Optional[str]` | Keep only runs of this family (new in v2) |
| `tier` | `Literal['window', 'raw', 'peratom']` | Which sampling tier to plot (new in v2) |
| `use_scientific_notation` | `Optional[bool]` |  |
| `average_first_n_timesteps` | `Optional[int]` |  |
| `average_timestep_range` | `Optional[List[int]]` |  |
| `material` | `Optional[str]` | Material (required) |
| `dataset` | `Optional[str]` | Stored dataset holding the run |
| `layer` | `Optional[int]` | Layers of the stack (default 2) |
| `rows` | `Optional[List[Annotated[Union[frictionsim2d.postprocessing.plot_config.SideRow, frictionsim2d.postprocessing.plot_config.TopRow, frictionsim2d.postprocessing.plot_config.TraceRow, frictionsim2d.postprocessing.plot_config.GapRow, frictionsim2d.postprocessing.plot_config.EnergyBalanceRow], FieldInfo(annotation=NoneType, required=True, discriminator='kind')]]]` | The panel, top to bottom (default: the legacy AFM layout) |
| `columns` | `Optional[Literal['load', 'angle']]` | What the columns sweep (default 'load'); the other one gives a figure per value |
| `loads` | `Optional[List[float]]` | Loads, nN or GPa (default: every load of the run) |
| `angles` | `Optional[List[float]]` | Angles, degrees (default: every angle of the run; legacy layout: 0) |
| `scale` | `Optional[Literal['shared_passing', 'shared', 'own']]` | y scale of trace, gap and energy rows: 'shared' across the columns, 'shared_passing' from the points that passed with the others tagged off scale, 'own' per column (default: gap rows shared, others own) |
| `status_title` | `Optional[bool]` | A failing point's status under its column title (default true) |
| `end_marker` | `Optional[bool]` | Dotted line where a trace stops short of the longest one |
| `traces_file` | `Optional[frictionsim2d.postprocessing.plot_config.TableSource]` | integrity_traces; a row drawing more than temp_sheet_3d / comz_L1 / comz_L2 needs params {"channels": "all"} |
| `status_file` | `Optional[frictionsim2d.postprocessing.plot_config.TableSource]` | run_id, force, status (and angle) |
| `title_status` | `Literal['completion', 'verdict']` | Dataset panels: 'completion' titles a failed-integrity run as finished (as the published panels); 'verdict' shows its integrity verdict |
| `dpi` | `Optional[int]` |  |

### `integrity_panel` row `side`

Side view of the final snapshot: position along an in-plane axis against z.

| field | type | meaning |
|---|---|---|
| `label` | `Optional[str]` | y label of the first column |
| `height` | `Optional[float]` | Relative row height |
| `kind` | `Literal['side']` |  |
| `groups` | `Optional[List[str]]` | Settings groups drawn in colour (default: every layer_<i>, upper first, not in context) |
| `context` | `Optional[List[str]]` | Groups drawn grey behind them (tip_all, a fixed or driven layer) |
| `colors` | `Optional[Dict[str, str]]` | group -> colour |
| `axis` | `Optional[Literal['slide', 'x', 'y']]` | Horizontal axis: 'slide' (default), the point's sliding direction (x at 0 degrees); or 'x' / 'y' |
| `zlim` | `Optional[List[float]]` | [below, above] the median z of the coloured groups (default: every drawn atom, 4 A margin) |

### `integrity_panel` row `top`

Top view of one layer of the final snapshot, wrapped into the box.

| field | type | meaning |
|---|---|---|
| `label` | `Optional[str]` | y label of the first column |
| `height` | `Optional[float]` | Relative row height |
| `kind` | `Literal['top']` |  |
| `layer` | `Optional[int]` | Layer number: group layer_<n> (required) |
| `color` | `Optional[str]` |  |
| `show_T` | `Optional[bool]` | The layer's end-of-slide kinetic temperature (COM drift removed), from the snapshot's velocities |

### `integrity_panel` row `trace`

Window channels of the point against sample.

| field | type | meaning |
|---|---|---|
| `label` | `Optional[str]` | y label of the first column |
| `height` | `Optional[float]` | Relative row height |
| `kind` | `Literal['trace']` |  |
| `channels` | `Optional[List[str]]` | integrity_traces columns (required); one line each |
| `ylim` | `Optional[List[float]]` |  |
| `ref` | `Optional[float]` | Dashed reference line (a target T) |
| `band` | `Optional[Literal['heating_sigma']]` | Shade ref +- heating_sigma sigma_T, the integrity verdict's heating threshold (needs ref) |
| `band_sigma` | `Optional[float]` | Sigmas of the band (default: integrity.heating_sigma, 8) |
| `band_groups` | `Optional[List[str]]` | Groups whose atom count sets sigma_T (default: AFM every layer; sheet the interior layers, as the verdict counts) |

### `integrity_panel` row `gap`

Interlayer gaps from the layer COM heights.

| field | type | meaning |
|---|---|---|
| `label` | `Optional[str]` | y label of the first column |
| `height` | `Optional[float]` | Relative row height |
| `kind` | `Literal['gap']` |  |
| `pairs` | `Optional[List[List[int]]]` | [[upper, lower], ...]: comz_L<upper> - comz_L<lower> (default: every adjacent pair) |
| `relative` | `Optional[bool]` | Minus the start of each gap |

### `integrity_panel` row `energy_balance`

Thermostat heat removed (Q) against frictional work done (W), in eV.

| field | type | meaning |
|---|---|---|
| `label` | `Optional[str]` | y label of the first column |
| `height` | `Optional[float]` | Relative row height |
| `kind` | `Literal['energy_balance']` |  |
| `heat` | `Optional[List[str]]` | Cumulative thermostat tallies, summed (default: sheet w_thermostat_center; AFM w_thermostat_tip, w_thermostat_sub) |
| `force` | `Optional[List[str]]` | [fx, fy] (default lfx, lfy), nN |
| `slip_pair` | `Optional[List[int]]` | [upper, lower]: the displacement is comx/comy_L<upper> minus L<lower> (sheet default: the shearing interface, n//2+1 over n//2) |
| `displacement` | `Optional[List[str]]` | [x, y] channels instead of slip_pair (AFM default tipx, tipy) |
| `sign` | `Optional[float]` | W = sign * sum(f . dx) (default -1 with slip_pair: the interface force opposes the slip; +1 with displacement) |

