## WFD summary

### Data prod

#### Usage: plot_scripts/os_info/plot_summary_wfd_pixels.py
<pre>
[options]

Script to plot pixel level OS infos

Options:
  -h, --help            show this help message and exit
  --dbList=DBLIST       dbName to process [list_db.csv]
  --dbDir=DBDIR         dbDir of the OS to process [../wfd_pixels_nov2026]
  --nside=NSIDE         healpix nside parameter [64]
  --ebvofMW_max=EBVOFMW_MAX
                        E(B-V) max [0.25]
  --nproc=NPROC         nproc for multiprocessing [8]
  --plots=PLOTS         plots to display [nvisits_10yrs,
                        slices_db,slices_summary]
  --config=CONFIG       plots to display
                        [config_ana_selplot_fbs_5.3_nov2026.csv]

</pre>

#### Results

[Visit density - RA > 180](density_nvisits_dec_slices_baseline_ra_ge_180.png)

[Nstripes vs year - RA > 180](nstripes_summary_ra_ge_180.png)

[summary: year types](os_year_types.csv)