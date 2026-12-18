"""Convert raw MERRA-2 collections into the daily files Prithvi WxC reads.

Outputs, per day (exact names expected by PrithviWxC/dataloaders/merra2.py):
    MERRA2_sfc_YYYYMMDD.nc   20 surface + 4 static variables, 8 times (00..21Z every 3 h)
    MERRA_pres_YYYYMMDD.nc   10 variables on 14 model levels, 8 times

Raw inputs (GES DISC names, e.g. MERRA2_400.<collection>.YYYYMMDD.nc4), found anywhere under raw_dir:
    inst1_2d_asm_Nx (M2I1NXASM)  inst3_3d_asm_Nv (M2I3NVASM)
    tavg1_2d_flx_Nx (M2T1NXFLX)  tavg1_2d_lnd_Nx (M2T1NXLND)  tavg1_2d_rad_Nx (M2T1NXRAD)
    const_2d_asm_Nx (M2C0NXASM)  const_2d_ctm_Nx (M2C0NXCTM)   [time-invariant, *.00000000.nc4]

Conventions, verified to reproduce the Hugging Face file MERRA2_sfc_20200101.nc exactly:
    * Instantaneous fields: sampled at 00, 03, ..., 21 UTC.
    * Hourly time-averaged fields (stamped HH:30): value at hour t is the mean of the
      t-0:30 and t+0:30 averages; at 00Z only 00:30 is used (each day uses its own file).
    * Land-only fields over ocean: GWETROOT = 1, LAI = 0.
    * Statics are 2-D (lat, lon); FRACI is the month's climatological map from const_2d_ctm_Nx.
"""

import glob
import logging
import os

import numpy as np
import xarray as xr

HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

# Surface variables in the order of the reference file.
MERRA_VARIABLES = {
    "sfc": {"inst1_2d_asm_Nx": ["U10M", "V10M", "T2M", "QV2M", "PS", "SLP", "TS", "TQI", "TQL", "TQV"]},
    "soil": {"tavg1_2d_lnd_Nx": ["GWETROOT", "LAI"]},
    "flux": {"tavg1_2d_flx_Nx": ["EFLUX", "HFLUX", "Z0M", "PRECTOT"]},
    "radiation": {"tavg1_2d_rad_Nx": ["LWGEM", "LWGAB", "LWTUP", "SWGNT", "SWTNT"]},
    "pres": {"inst3_3d_asm_Nv": ["U", "V", "T", "QV", "OMEGA", "PL", "H", "CLOUD", "QI", "QL"]},
    "static1": {"const_2d_asm_Nx": ["PHIS", "FRLAND"]},
    "static2": {"const_2d_ctm_Nx": ["FROCEAN", "FRACI"]},
    # MERRA-2 model levels used by Prithvi WxC (1 = top, 72 = surface).
    "levels": [72, 71, 68, 63, 56, 53, 51, 48, 45, 44, 43, 41, 39, 34],
}

# Ocean/no-land fill values for land-only collections.
LAND_FILL = {"GWETROOT": 1.0, "LAI": 0.0}


def get_default_merra_variables():
    return MERRA_VARIABLES


def _collection(group):
    (kw, names), = MERRA_VARIABLES[group].items()
    return kw, names


def _find(raw_dir, pattern):
    files = sorted(glob.glob(os.path.join(raw_dir, "**", pattern), recursive=True))
    if not files:
        raise FileNotFoundError(f"No file matching {pattern} under {raw_dir}")
    return files


def _target_times(date_str):
    day = np.datetime64(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}T00:00", "ns")
    return day + np.array(HOURS, dtype="timedelta64[h]").astype("timedelta64[ns]")


def extract_inst(raw_dir, group, date_str, levels=None):
    """Instantaneous collection sampled at the 8 synoptic 3-hourly times."""
    kw, names = _collection(group)
    (f,) = _find(raw_dir, f"*.{kw}.{date_str}.nc4")
    ds = xr.open_dataset(f)[names]
    ds = ds.sel(time=_target_times(date_str))
    if levels is not None:
        ds = ds.sel(lev=levels)
    return ds


def extract_tavg(raw_dir, group, date_str):
    """Hourly time-averaged collection interpolated to the 8 synoptic times (see module docstring)."""
    kw, names = _collection(group)
    (f,) = _find(raw_dir, f"*.{kw}.{date_str}.nc4")
    ds = xr.open_dataset(f)[names].load()
    half = np.timedelta64(30, "m")
    out = []
    for t in _target_times(date_str):
        after = ds.sel(time=t + half).drop_vars("time")
        if t.astype("datetime64[D]") == t:  # 00Z: only the day's first average is available
            out.append(after)
        else:
            out.append(0.5 * (ds.sel(time=t - half).drop_vars("time") + after))
    res = xr.concat(out, dim="time").assign_coords(time=_target_times(date_str))
    for v in names:
        res[v].attrs = ds[v].attrs
        if v in LAND_FILL:
            res[v] = res[v].fillna(LAND_FILL[v])
    return res


def extract_static(raw_dir, group, month):
    kw, names = _collection(group)
    (f,) = _find(raw_dir, f"*.{kw}.00000000.nc4")
    ds = xr.open_dataset(f)[names]
    ds = ds.isel(time=month - 1 if ds.sizes["time"] == 12 else 0)
    return ds.drop_vars("time")


def process_sfc_data(date_str, raw_dir, output_folder):
    month = int(date_str[4:6])
    parts = [extract_inst(raw_dir, "sfc", date_str)]
    parts += [extract_tavg(raw_dir, g, date_str) for g in ("soil", "flux", "radiation")]
    parts += [extract_static(raw_dir, "static1", month), extract_static(raw_dir, "static2", month)]
    merged = xr.merge(parts, combine_attrs="override")
    out = os.path.join(output_folder, f"MERRA2_sfc_{date_str}.nc")
    merged.to_netcdf(out)
    logging.info("wrote %s", out)
    return out


def process_pres_data(date_str, raw_dir, output_folder):
    ds = extract_inst(raw_dir, "pres", date_str, levels=MERRA_VARIABLES["levels"])
    out = os.path.join(output_folder, f"MERRA_pres_{date_str}.nc")
    ds.to_netcdf(out, unlimited_dims=["time"])
    logging.info("wrote %s", out)
    return out


def process_day(date_str, raw_dir, output_folder, sfc=True, pres=True):
    """Write MERRA2_sfc_<date>.nc and MERRA_pres_<date>.nc for one YYYYMMDD date."""
    os.makedirs(output_folder, exist_ok=True)
    outs = []
    if sfc:
        outs.append(process_sfc_data(date_str, raw_dir, output_folder))
    if pres:
        outs.append(process_pres_data(date_str, raw_dir, output_folder))
    return outs
