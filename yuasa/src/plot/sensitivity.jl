# === sensitivity and data availability ===

function sensitivity_axis(position, parameter; e_max)
    label, unit, ticks = Dict(
        :R0 => (rich("R", subscript("0")), "mΩ", [0.3, 1, 3]),
        :k => (rich("κ"), "K", [200, 600, 2000, 6000]),
        :τ => (rich("τ"), "s", [80, 250, 800, 2500]),
    )[parameter]
    title = parameter == :R0 ? label : rich(label, subscript(" "))  # blank subscript: all titles at one height
    return Axis(
        position; title, titlesize = 16, xlabel = rich(label, " / $unit"), ylabel = "Error / mV",
        xscale = log10, xticks = (ticks, [@sprintf("%g", x) for x in ticks]), yticks = 0:4:e_max,
        limits = (nothing, nothing, 0, e_max), xautolimitmargin = (0, 0), xgridvisible = false, ygridvisible = false,
    )
end

# rows of `fits` around the lowest voltage error that stay within `tol` mV of it
function plausible_rows(fits; tol)
    best = argmin(fits.v_rmse)
    too_high = >(fits.v_rmse[best] + tol)
    lo = something(findprev(too_high, fits.v_rmse, best), 0) + 1
    hi = something(findnext(too_high, fits.v_rmse, best), nrow(fits) + 1) - 1
    return lo:hi
end

"""
    plot_sensitivity(df; tol = 0.5, f_max = 5, Δ_max = 20, e_max = 16) -> Figure

Sensitivity of one cell to R0, κ and τ, one column each: (A) voltage and OCV error over the varied
value, (B) OCV and its change relative to the estimate, (C) R1. `df` holds the
[`calc_sensitivity`](@ref) rows of the cell with [`add_ocv_error`](@ref), with ascending factors that
include 1.

The shaded range in A spans the calculated values around the lowest voltage error that stay within
`tol` mV of it. B and C show the curves from 1/`f_max` to `f_max` times the estimate. The axes end at
`e_max` mV for the errors and at ±`Δ_max` mV for the change of the OCV.
"""
function plot_sensitivity(df; tol = 0.5, f_max = 5, Δ_max = 20, e_max = 16, size = (700, 684))
    fig = Figure(; size, figure_padding = (4, 8, 4, 4))
    c_v, c_ocv = Makie.wong_colors()[2:3]
    balance = cgrad(:balance)
    c_lower = (balance[0.33], 0.28)
    c_higher = (balance[0.67], 0.28)
    colormap = cgrad(balance[range(0.08, 0.92, 256)])
    colorrange = (-log10(f_max), log10(f_max))

    axs = Matrix{Axis}(undef, 3, 3)  # OCV, ΔOCV and R1
    shown_ocv, shown_r1 = Float64[], Float64[]  # curve values the axis limits must include
    for (col, parameter) in enumerate([:R0, :k, :τ])
        fits = subset(df, :parameter => ByRow(==(parameter)))
        estimate = only(subset(fits, :factor => ByRow(==(1))))
        plausible = plausible_rows(fits; tol)
        lo, hi = extrema(fits.value[plausible])
        append!(shown_ocv, fits.ocv[plausible]...)
        append!(shown_r1, fits.r1[plausible]...)

        ax = sensitivity_axis(fig[1, col], parameter; e_max)
        vspan!(ax, lo, clamp(estimate.value, lo, hi); color = c_lower)
        vspan!(ax, clamp(estimate.value, lo, hi), hi; color = c_higher)
        vlines!(ax, [estimate.value]; color = :black, linewidth = 2)
        lines!(ax, fits.value, fits.v_rmse; color = c_v, linewidth = 2.5)
        lines!(ax, fits.value, fits.ocv_rmse; color = c_ocv, linewidth = 2.5, linestyle = :dash)
        col > 1 && hideydecorations!(ax; ticks = false)

        (; q) = estimate
        curves = [
            (fits.ocv, estimate.ocv),
            ([(ocv - estimate.ocv) * 1000 for ocv in fits.ocv], zero(q)),
            (fits.r1, estimate.r1),
        ]
        order = sortperm(abs.(log10.(fits.factor)); rev = true)  # curves near the estimate on top
        filter!(k -> 1 / f_max <= round(fits.factor[k]; sigdigits = 2) <= f_max, order)
        for (row, (y, y_estimate)) in enumerate(curves)
            axs[row, col] = ax = Axis(fig[row + 2, col]; xticks = -50:25:0, xgridvisible = false, ygridvisible = false)
            for k in order
                lines!(ax, q, y[k]; color = fill(log10(fits.factor[k]), length(q)), colormap, colorrange, linewidth = 1.6)
            end
            lines!(ax, q, y_estimate; color = :black, linewidth = 2)
            xlims!(ax, extrema(q)...)
        end
    end

    axs[1, 1].ylabel = "OCV / V"
    axs[2, 1].ylabel = "ΔOCV / mV"
    axs[3, 1].ylabel = rich("R", subscript("1"), " / mΩ")
    ocv_lo, ocv_hi = extrema(shown_ocv)
    foreach(ax -> ylims!(ax, ocv_lo - 0.04, ocv_hi + 0.04), axs[1, :])
    foreach(ax -> ylims!(ax, -Δ_max, Δ_max), axs[2, :])
    foreach(ax -> ylims!(ax, 0, 1.08 * maximum(shown_r1)), axs[3, :])
    foreach(ax -> hidexdecorations!(ax; ticks = false), axs[1:2, :])
    foreach(ax -> hideydecorations!(ax; ticks = false), axs[:, 2:3])
    Label(fig[6, 1:3], "Cumulative charge / Ah"; tellwidth = false)

    factors = [1 / f_max, 0.5, 1, 2, f_max]
    ticks = (log10.(factors), [@sprintf("×%.2g", f) for f in factors])
    Colorbar(fig[3:5, 4]; colormap, colorrange, ticks, label = "Relative to model estimate")
    shaded = [
        PolyElement(color = c_lower, points = Point2f[(0, 0), (0.5, 0), (0.5, 1), (0, 1)]),
        PolyElement(color = c_higher, points = Point2f[(0.5, 0), (1, 0), (1, 1), (0.5, 1)]),
    ]
    entries = [
        LineElement(color = c_v, linewidth = 3) => "Voltage error",
        LineElement(color = c_ocv, linewidth = 3, linestyle = :dash) => "OCV error",
        LineElement(color = :black, linewidth = 2.5) => "Model estimate",
        shaded => "Voltage error within $tol mV of minimum",
    ]
    Legend(
        fig[2, 1:4], first.(entries), last.(entries);
        orientation = :horizontal, nbanks = 2, framevisible = false, rowgap = 0, colgap = 14,
    )
    for (tag, row) in (("A", 1), ("B", 3), ("C", 5))
        Label(fig[row, 1, TopLeft()], tag; font = :bold, fontsize = 18, halign = :left, padding = (0, 0, 4, 0))
    end
    colgap!(fig.layout, 10)
    rowgap!(fig.layout, 6)
    return fig
end

"""
    plot_sensitivity_overview(df; e_max = 16) -> Figure

Voltage and OCV error over R0, κ and τ for many cells, as median and 10–90 % band. `df` holds the
[`calc_sensitivity`](@ref) rows of all cells with [`add_ocv_error`](@ref), with 1 among the factors.
Each point is one factor, drawn at the median value over the cells. The error axis ends at `e_max` mV.
"""
function plot_sensitivity_overview(df; e_max = 16, size = (700, 260))
    fig = Figure(; size, figure_padding = (4, 12, 4, 4))
    c_v, c_ocv = Makie.wong_colors()[2:3]

    for (col, parameter) in enumerate([:R0, :k, :τ])
        ax = sensitivity_axis(fig[1, col], parameter; e_max)
        fits = subset(df, :parameter => ByRow(==(parameter)))
        groups = groupby(fits, :factor; sort = true)
        value = [median(group.value) for group in groups]
        for (error, color, linestyle) in ((:v_rmse, c_v, :solid), (:ocv_rmse, c_ocv, :dash))
            quantiles(p) = [quantile(group[!, error], p) for group in groups]
            band!(ax, value, quantiles(0.1), quantiles(0.9); color = (color, 0.22))
            lines!(ax, value, quantiles(0.5); color, linestyle, linewidth = 2.5)
        end
        vlines!(ax, [median(fits.value[fits.factor .== 1])]; color = :black, linewidth = 2)
        col > 1 && hideydecorations!(ax; ticks = false)
    end

    entries = [
        [PolyElement(color = (c_v, 0.22)), LineElement(color = c_v, linewidth = 3)] => "Voltage error",
        [PolyElement(color = (c_ocv, 0.22)), LineElement(color = c_ocv, linewidth = 3, linestyle = :dash)] => "OCV error",
        LineElement(color = :black, linewidth = 2.5) => "Model estimate (median)",
    ]
    Legend(fig[2, 1:3], first.(entries), last.(entries); orientation = :horizontal, framevisible = false)
    colgap!(fig.layout, 12)
    return fig
end

"""
    plot_learning(df, measured, model, sol; show_voltage = true) -> Figure

OCV, R1 and their correlation at the same charge for one cell, one column per stage of
[`calc_learning`](@ref). Bands are ±2 standard deviations. `measured` is the measured OCV `(; q, μ)`
on the charge axis of the cell. The top row shows the measured voltage from the cell's `model` and
`sol`, dark up to the time of the stage; `show_voltage = false` leaves it out.
"""
function plot_learning(df, measured, model, sol; show_voltage = true, size = (700, show_voltage ? 624 : 456))
    fig = Figure(; size, figure_padding = (4, 10, 4, 4))
    color = Makie.wong_colors()[1]
    top = show_voltage ? 2 : 0  # layout rows above the OCV

    if show_voltage
        (; zt, Ts) = model.kf.p
        t = (sol.idx .- 1) .* Ts ./ 3600
        v = StatsBase.reconstruct(zt.v, first.(sol.yt))
        Label(fig[1, 1:4], "Time / h"; tellwidth = false)
        for (col, t_stage) in enumerate(df.t)
            ax = Axis(
                fig[2, col]; ylabel = "Voltage / V", xticks = 0:4:12, xaxisposition = :top,
                xgridvisible = false, ygridvisible = false,
            )
            used = t .<= t_stage
            lines!(ax, t, v; color = :gray80, linewidth = 1)
            t_stage > 0 && lines!(ax, t[used], v[used]; color = :gray20, linewidth = 1)
            vlines!(ax, [t_stage]; color = Makie.wong_colors()[2], linewidth = 2)
            xlims!(ax, -0.15, 12.65)
            ylims!(ax, 3.4, 4.2)
            col > 1 && hideydecorations!(ax; ticks = false)
        end
    end

    axs = Matrix{Axis}(undef, 3, 4)
    for (col, row) in enumerate(eachrow(df))
        (; q, ocv, ocv_σ, r1, r1_σ, ρ) = row

        title = @sprintf("%s\nt = %.1f h", row.stage, row.t)
        axs[1, col] = ax = Axis(fig[top + 1, col]; title, titlefont = :regular)
        band!(ax, q, ocv - 2ocv_σ, ocv + 2ocv_σ; color = (color, 0.25))
        lines!(ax, q, ocv; color, linewidth = 2)
        lines!(ax, measured.q, measured.μ; color = :black, linewidth = 1.5, linestyle = :dash)
        ylims!(ax, 3.4, 4.2)

        axs[2, col] = ax = Axis(fig[top + 2, col])
        band!(ax, q, r1 - 2r1_σ, r1 + 2r1_σ; color = (color, 0.25))
        lines!(ax, q, r1; color, linewidth = 2)
        ylims!(ax, 0, 8)

        axs[3, col] = ax = Axis(fig[top + 3, col]; yticks = -1:1:1)
        hlines!(ax, [0]; color = :gray60, linestyle = :dash)
        lines!(ax, q, ρ; color, linewidth = 2)
        ylims!(ax, -1.05, 1.05)
    end

    for ax in axs
        ax.xticks = -50:25:0
        ax.xgridvisible = false
        ax.ygridvisible = false
        xlims!(ax, extrema(df.q[1])...)
    end
    axs[1, 1].ylabel = "OCV / V"
    axs[2, 1].ylabel = rich("R", subscript("1"), " / mΩ")
    axs[3, 1].ylabel = rich("Correlation\nOCV–R", subscript("1"))
    foreach(ax -> hidexdecorations!(ax; ticks = false), axs[1:2, :])
    foreach(ax -> hideydecorations!(ax; ticks = false), axs[:, 2:4])

    Label(fig[top + 4, 1:4], "Cumulative charge / Ah"; tellwidth = false)
    estimate = [PolyElement(color = (color, 0.25)), LineElement(; color, linewidth = 2)]
    reference = LineElement(color = :black, linewidth = 1.5, linestyle = :dash)
    Legend(fig[top + 5, 1:4], [estimate, reference], ["Model estimate: μ ± 2σ", "Measured OCV"]; orientation = :horizontal, framevisible = false)
    rowsize!(fig.layout, top + 3, Fixed(70))
    rowgap!(fig.layout, 6)
    colgap!(fig.layout, 10)
    return fig
end
