"""Write the tissue the solver needs to one small file, from a saved BETSE state.

usage: <python of the BETSE environment> export_tissue.py <saved state> <out.npz>

The only script of this study that needs BETSE. It copies the cells, their
neighbours, areas, volumes and constants; nothing is fitted or rounded. It
stops if the state uses a feature the solver does not have.
"""
import copy
import sys

import numpy as np


def bitmap_map(cells):
    """The linear map from a 40 x 40 grid of image values to the cells, as
    BETSE's gradient_bitmap applies it (one smoothing pass, then lookup)."""
    from betse.science.math.finitediff import integrator

    shape = cells.X.shape
    out = np.zeros((len(cells.cell_i), shape[0] * shape[1]))
    for k in range(out.shape[1]):
        unit = np.zeros(out.shape[1])
        unit[k] = 1.0
        out[:, k] = integrator(unit.reshape(shape), sharp=0.5).ravel()[cells.map_cell2ecm]
    return out


def main(state, out):
    from betse.lib.pickle import pickles
    from betse.science import sim_toolbox as stb

    sim, cells, p = pickles.load(state)
    anion = sim.grn.core.molecules["Anion"]
    (channel,) = sim.grn.core.channels.values()
    alpha = "((np.ones(sim.mdl))*((1/(1 + (self.mem_concs['Anion']/0.1)**1.0))))"
    checks = {
        "one molecule": len(sim.grn.core.molecules) == 1,
        "no reactions, transporters or modulators":
            not (sim.grn.core.reactions or sim.grn.core.transporters or sim.grn.core.modulators),
        "potassium leak channel": channel.channel_core.ions == ["K"]
            and type(channel.channel_core).__name__ == "KLeak",
        "Anion inhibits with K = 0.1, n = 1": channel.alpha_eval_string == alpha,
        "Anion carries no charge into the voltage": anion.scale_factor == 0.0,
        "Anion does not cross the membrane": anion.Dm == 0.0,
        "no extra decay": anion.decay_max == 0.0 and anion.modify_time_factor == 1.0,
        "uniform production": np.ptp(np.asarray(anion.growth_mod_function_cells) * 1.0) == 0.0,
        "no extracellular spaces": p.is_ecm is False,
        "voltage-sensitive junctions, none blocked":
            p.v_sensitive_gj is True and np.all(np.asarray(sim.gj_block) == 1),
        "fully open channel": np.all(np.asarray(channel.channel_core.P) == 1.0),
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("the solver does not cover this state: " + "; ".join(failed))

    mem, nn = np.asarray(cells.mem_i), np.asarray(cells.nn_i)
    first = mem < nn                              # each junction once
    i, j = np.asarray(cells.cell_nn_i)[first].T
    area = np.asarray(cells.mem_sa)[first]
    if not np.allclose(area, np.asarray(cells.mem_sa)[nn[first]], rtol=1e-12):
        raise SystemExit("the two sides of a junction differ in area")

    def one(x):
        x = np.unique(np.asarray(x, dtype=float))
        if np.ptp(x) > 1e-12 * np.abs(x).max():
            raise SystemExit("a constant differs between cells")
        return float(x[0])

    weight = np.dot(cells.M_sum_mems, cells.mem_sa) / cells.cell_sa
    g_k = one(stb.get_conductivity(channel.maxDm, sim.grn.core.zmol["K"],
                                   sim.cbar_dic["K"], p.tm, p))
    # BETSE sets the voltage from the cells' charge when a phase starts.
    fresh = copy.deepcopy(sim)
    fresh.update_V(cells, p)
    gj = sim.gj_funk
    np.savez_compressed(
        out,
        i=i, j=j, area=area, volume=cells.cell_vol, centres=cells.cell_centres,
        G_gj=sim.G_gj, G_L=sim.G_Leak, G_K=g_k * weight, E_L=one(sim.E_Leak),
        E_K=one(sim.rev_E_dic["K"]), K_half=0.1, cm=p.cm, dt=p.dt,
        D=anion.Dgj, length=cells.gj_len, z=anion.z, volts=p.R * p.T / p.F,
        production=anion.r_production * one(anion.growth_mod_function_cells),
        decay=anion.r_decay / anion.gad_scale_factor,
        gj_lamb=gj.lamb, gj_a1=gj.A1, gj_a2=gj.A2, gj_vth=p.gj_vthresh, gj_min=p.gj_min,
        v_start=np.asarray(fresh.vm_ave), grid=np.array(cells.X.shape),
        extent=np.array([cells.xmin, cells.xmax, cells.ymin, cells.ymax]),
        bitmap_map=bitmap_map(cells), c_unit=anion.c_cello)
    print(f"{out}: {len(cells.cell_vol)} cells, {len(i)} junctions")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
