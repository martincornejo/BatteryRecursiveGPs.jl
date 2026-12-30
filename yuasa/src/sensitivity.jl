# === sensitivity to R0, k and τ ===

"""
    calc_sensitivity(models, sols, ϑ, ids, factors) -> DataFrame

Estimate OCV and R1 of each cell again with one of R0, κ and τ held at `factors` times its estimate
and the other two held at their estimates, threaded. `models` and `sols` come from
[`fit_cells`](@ref), `ϑ` holds the hyperparameters of that fit. The figures need `factors` in
ascending order, with 1 among them.

One row per fit: the varied `parameter` (`:R0`, `:k` for κ or `:τ`) with its `factor` and `value`
(mΩ, K or s), the RMSE `v_rmse` (mV) of the open-loop voltage ([`eval_model`](@ref)), and the curves
`ocv` (V) and `r1` (mΩ) over the charge `q` (Ah).
"""
function calc_sensitivity(models, sols, ϑ, ids, factors)
    ecm = Dict(row.id => row for row in eachrow(calc_ecm_parameters(models, sols, ids)))
    jobs = [(; id, parameter, factor) for factor in factors, parameter in [:R0, :k, :τ], id in ids] |> vec

    runs = thread_map(jobs) do (; id, parameter, factor)
        (; u, y) = sols[id]
        held = Dict(p => ecm[id][p] for p in [:R0, :k, :τ])
        held[parameter] *= factor
        value = held[parameter]

        # start at the held values without uncertainty
        θ = scale_θ(u, y, ϑ[id])
        r0 = (; θ.r0..., σ0 = 0.0)
        arr = (; θ.arr..., k0 = held[:k], σ0_k = 0.0)
        rc = (; θ.rc..., τ0 = held[:τ], σ0_τ = 0.0)
        θ = merge(θ, (; r0μ = held[:R0] * 1.0e-3, r0, arr, rc))

        (; model, sol) = fit_model(YuasaModel, u, y, θ, models[id].kf.p.zt)
        ocv = gp_ocv(model, sol)
        r1 = gp_r1(model, sol)
        (; sol_eval) = eval_model(model, sol)
        (; e) = voltage_error(model, sol_eval)
        (; id, parameter, factor, value, v_rmse = sqrt(mean(abs2, e)) * 1000, ocv.q, ocv = ocv.μ, r1 = r1.μ .* 1000)
    end
    return DataFrame([runs[job] for job in jobs])
end


# === data availability ===

# posterior correlation of OCV and R1 at the same charge
function calc_ocv_r1_correlation(model, ocv_post, r1_post)
    (; kf) = model
    (; ocv, r1, zt, Σid) = kf.p
    q̂ = StatsBase.transform(zt.q, ocv_post.q)
    H_ocv = cov(ocv.gp, q̂, ocv.b0) * ocv.Σ0⁻¹
    H_r1 = cov(r1.gp, q̂, r1.b0) * r1.Σ0⁻¹
    Σ = ComponentMatrix(kf.R, Σid)[:ocv, :r1]
    σ_ocv_r1 = diag(H_ocv * Σ * H_r1') .* zt.v.scale .* zt.r.scale
    return σ_ocv_r1 ./ (ocv_post.σ .* r1_post.σ)
end

"""
    calc_learning(models, sols, ϑ, ids; t_cycle) -> DataFrame

Estimate of each cell at four stages of the filter run, threaded: `"Prior"`, `"Half cycle"` (up to the
lowest charge of the first cycle, which can include the rest after the discharge), `"Full cycle"` (the
first `t_cycle` hours) and `"Two cycles"` (the whole window). All stages use the same hyperparameters
`ϑ`, scaled to the whole window.

One row per cell and stage: the name `stage`, the time `t` in hours and, over the charge `q` (Ah), the
curves `ocv` (V) and `r1` (mΩ), their standard deviations `ocv_σ` and `r1_σ`, and their correlation
`ρ` at the same charge.
"""
function calc_learning(models, sols, ϑ, ids; t_cycle)
    runs = thread_map(ids) do id
        sol = sols[id]
        (; u, y) = sol
        (; zt, Ts) = models[id].kf.p
        model = YuasaModel(scale_θ(u, y, ϑ[id]), zt)

        k_cycle = round(Int, t_cycle * 3600 / Ts)
        k_discharge = argmin([x.q for x in u[1:k_cycle]])
        stages = [
            "Prior" => 1:0,
            "Half cycle" => 1:k_discharge,
            "Full cycle" => (k_discharge + 1):k_cycle,
            "Two cycles" => (k_cycle + 1):length(u),
        ]
        map(stages) do (stage, steps)
            run_kf!(model, u[steps], y[steps])
            ocv = gp_ocv(model, sol)
            r1 = gp_r1(model, sol)
            ρ = calc_ocv_r1_correlation(model, ocv, r1)
            (; id, stage, t = last(steps) * Ts / 3600, ocv.q, ocv = ocv.μ, ocv_σ = ocv.σ, r1 = r1.μ .* 1000, r1_σ = r1.σ .* 1000, ρ)
        end
    end
    return DataFrame(reduce(vcat, runs[id] for id in ids))
end

"""
    calc_second_cycle_error(models, sols, ϑ, ids; t_cycle) -> DataFrame

RMSE (mV) of the open-loop voltage of each cell in the second cycle, which starts after `t_cycle`
hours, threaded. One row per cell: `v_rmse_first` with the parameters learned from the first cycle
only and `v_rmse_both` with those of the fitted model, learned from both. Both use the same
hyperparameters `ϑ`, selected on and scaled to the whole window.
"""
function calc_second_cycle_error(models, sols, ϑ, ids; t_cycle)
    runs = thread_map(ids) do id
        (; u, y) = sols[id]
        (; zt, Ts) = models[id].kf.p
        k_cycle = round(Int, t_cycle * 3600 / Ts)

        model = YuasaModel(scale_θ(u, y, ϑ[id]), zt)
        run_kf!(model, u[1:k_cycle], y[1:k_cycle])
        sol = run_kf!(model, u[(k_cycle + 1):end], y[(k_cycle + 1):end]; tt = 0)
        e_first = voltage_error(model, sol).e

        (; sol_eval) = eval_model(models[id], sols[id])
        (; t, e) = voltage_error(models[id], sol_eval)
        e_both = e[t .>= k_cycle * Ts]
        (; id, v_rmse_first = sqrt(mean(abs2, e_first)) * 1000, v_rmse_both = sqrt(mean(abs2, e_both)) * 1000)
    end
    return DataFrame([runs[id] for id in ids])
end


# === comparison with the measured OCV ===

"""
    calc_ocv_error(q, ocv, measured; coverage = 0.9) -> (; ocv_rmse, b)

RMSE (mV) between an estimated OCV and a `measured` one, `(; q, μ)`, at the same charge. The two charge
axes have different origins, so the measured curve is moved by the offset `b` (Ah, `measured.q .+ b`)
that gives the lowest RMSE. The search covers ±10 Ah around the offset at which both curves start at
the same charge, and skips offsets where the measured curve covers less than the fraction `coverage`
of the estimated one. Not comparable to the `ocv_rmse` of [`calc_ocv_shape_validation`](@ref), which
compares at the same voltage.
"""
function calc_ocv_error(q, ocv, measured; coverage = 0.9)
    measured_ocv = LinearInterpolation(measured.μ, measured.q)
    q_lo, q_hi = extrema(measured.q)
    covered(b) = findall(x -> q_lo <= x - b <= q_hi, q)

    offsets = first(q) - q_lo .+ (-10:0.05:10)
    errors = map(filter(b -> length(covered(b)) >= coverage * length(q), offsets)) do b
        k = covered(b)
        (; ocv_rmse = sqrt(mean(abs2, ocv[k] .- measured_ocv(q[k] .- b))) * 1000, b)
    end
    return argmin(e -> e.ocv_rmse, errors)
end

"""
    add_ocv_error(df, measured) -> DataFrame

`df` with the [`calc_ocv_error`](@ref) columns `ocv_rmse` and `b` of each row's `ocv` curve.
`measured` maps each id to its measured curve.
"""
function add_ocv_error(df, measured)
    errors = [calc_ocv_error(row.q, row.ocv, measured[row.id]) for row in eachrow(df)]
    return hcat(df, DataFrame(errors))
end
