using YuasaAnalysis
using BatteryRecursiveGPs

using DataFrames, Dates, Intervals
using QuackIO
using Statistics
using CairoMakie


# How the errors, OCV and R1 react to R0, κ and τ, and how the estimates develop with more data.

example_id = (; p = 3, m = 3, c = 1)  # cell in the figures, any cell of `ref_ids`


# === Data ===

datadir = "yuasa/data/cycles/"
paramdir = "yuasa/data/hyperparams/"
valdir = "yuasa/data/validation/"
data = load_dataset(datadir)
ti = Interval(DateTime("2025-12-10T14:00:20"), DateTime("2025-12-11T02:30:20"))
t_cycle = 6.23  # end of the first cycle, hours after the start of `ti`

# cells with a comparable measured OCV: phase 3 without P3M5 (see validation.jl)
ref_ids = [(; p = 3, m, c) for m in [1, 2, 3, 4, 6, 7, 8, 9] for c in 1:12]
df_dch = read_parquet(DataFrame, valdir * "combined_log_20260131_200948.parquet")
df_chg = read_parquet(DataFrame, valdir * "combined_log_20260201_181000.parquet")
(; measured) = build_reference_curves(df_chg, df_dch, ref_ids);
measured = Dict(ref_ids .=> measured);


# === Model fits ===

cell_ϑ = load_hyperparams(paramdir * "cell_hyperparams.json", ref_ids)
@time (; cell_models, cell_sols) = fit_cells(data, cell_ϑ, ti, ref_ids);


# === Sensitivity ===

# varied value relative to the estimate, must contain 1: fine for one cell, coarse for all cells
factors_example = logrange(0.1, 10; length = 41)
factors = logrange(0.1, 10; length = 17)
@time fits_example = calc_sensitivity(cell_models, cell_sols, cell_ϑ, [example_id], factors_example);
@time fits_all = calc_sensitivity(cell_models, cell_sols, cell_ϑ, ref_ids, factors);
df_example = add_ocv_error(fits_example, measured)
df_sensitivity = add_ocv_error(fits_all, measured)

df_errors = combine(groupby(df_sensitivity, [:parameter, :factor]), [:value, :v_rmse, :ocv_rmse] .=> median)

fig_sensitivity = plot_sensitivity(df_example)
fig_overview = plot_sensitivity_overview(df_sensitivity)


# === Data availability ===

df_learning = calc_learning(cell_models, cell_sols, cell_ϑ, ref_ids; t_cycle)
df_stages = add_ocv_error(subset(df_learning, :t => ByRow(>(0))), measured)
df_stage_errors = combine(groupby(df_stages, :stage), [:t, :ocv_rmse] .=> median)

# voltage prediction of the second cycle, learned from the first cycle only and from both
df_second_cycle = calc_second_cycle_error(cell_models, cell_sols, cell_ϑ, ref_ids; t_cycle)
df_second_cycle_errors = combine(df_second_cycle, [:v_rmse_first, :v_rmse_both] .=> median)

fig_learning = let (; q, μ) = measured[example_id]
    b = last(subset(df_stages, :id => ByRow(==(example_id)))).b  # charge offset of the final estimate, for all stages
    df = subset(df_learning, :id => ByRow(==(example_id)))
    plot_learning(df, (; q = q .+ b, μ), cell_models[example_id], cell_sols[example_id])
end


# === Export ===
export_figs = false

if export_figs
    save("yuasa/figs/sensitivity.pdf", fig_sensitivity)
    save("yuasa/figs/sensitivity-overview.pdf", fig_overview)
    save("yuasa/figs/learning.pdf", fig_learning)
end
