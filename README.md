Code for

> **Discovering compositional, interpretable structure in social behavior**
>
> Yue Wan, Sai Koukuntla, Ahmed El Hady, Mikio Aoi, Adam S. Charles
>
> bioRxiv (2026), [doi 10.64898/2026.11.03.764108](https://doi.org/10.64898/2026.11.03.764108)

## Install

First create a new env to run this repo, then run check, expected out: PASS

```bash
conda create -n env_name python=3.11 pip
conda activate env_name
git clone https://github.com/YueWan1/social-dLDS.git
cd social-dLDS
python -m pip install -e .
bash reproduce.sh check             # packages, paths and inputs
```


Initiate ./julia/ and install packages for operator learning

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```


## Reproduce results and figures (No model fitting needed)

```bash
bash reproduce.sh data    # prepare the features and unpack the fitted coefficient traces under ./data_root/
bash reproduce.sh all     # plot figure panels to out/figures/ and result numbers into out/analyses/conclusions.md 
bash reproduce.sh refits  # optional robustness analysis for Table S7 and Fig. S1c
```


## Repo Structure

```text
social-dLDS/
├── reproduce.sh            
├── fit.sh                  Fit new models from input features
├── pyproject.toml
├── paths.yml               
├── features/               
│   ├── fetch_calms21.sh    
│   ├── fetch_open_field.sh 
│   ├── calms21_to_npy.py
│   ├── build_features.py   Build a feature array per session for one dataset
│   └── CHECKSUMS.sha256    Verify downloaded data files
├── derived/                Preprint's dLDS fits included in the checkout
│   ├── dyadic/             CalMS21 fit 
│   └── single/             Open-field fit 
├── social_dlds/            
│   ├── data/               Generate input features
│   ├── methods/            
│   └── plotting/           
├── analyses/               
├── plots/figures/
├── kpms/                   Analyse keypoint-MoSeq syllables for the comparison in Fig. 7
├── julia/                  official dLDS implementation
├── scripts/                Steps called by reproduce.sh
│   ├── check_env.py        
│   ├── data.py             
│   └── run.py              
├── CITATION.cff            
├── LICENSE                 
├── data_root/              
│   ├── data/               
│   └── dLDS/results/       
└── out/                    
    ├── analyses/           
    ├── figures/            
    └── statistics/kpms/   
```


## Read a result in `out/analyses/conclusions.md` 
## Redraw a panel

The `figures` command takes a filename from `plots/figures/`. For example, this command redraws Fig. 7f along with the other panels produced by `temporal_dynamics.py`.

```bash
bash reproduce.sh figures temporal_dynamics
```

## Data and published fits

| Input | Get it from |
| --- | --- |
| CalMS21 Task 1 keypoints and behaviour annotations | [CaltechDATA](https://doi.org/10.22002/D1.1991) |
| Single-mouse open-field keypoints | `open_field_2D.zip` from [Zenodo](https://doi.org/10.5281/zenodo.15171335) |
| CalMS21 dictionary and coefficient traces for 69 sessions | `F_universal.npy` and `coefficients_F30.tar.xz` in [derived/dyadic/](derived/dyadic/) |
| Single-mouse dictionary and coefficient traces | `F.npy` and `coefficients.tar.xz` in [derived/single/](derived/single/) |
| Published keypoint-MoSeq fit used in Fig. 7e and 7f | `keypoint_moseq_fit.tar.xz` from [release v0.2.0](https://github.com/YueWan1/social-dLDS/releases/tag/v0.2.0) |

To store data or outputs elsewhere, edit `data_root` or `out_root` in [paths.yml](paths.yml) before running the reproduction commands.

### Optional video frames

The photographs in Fig. 7d and 7e come from . To add those panels after the standard run, download the videos and .

```bash
bash reproduce.sh data --videos.  # download the original CalMS21 videos (about 26 GB)
bash reproduce.sh figures video_frames # redraw selected frames
```

### Get 14 additional CalMS21 refits dictionaries and coefficiant traces

```bash
bash reproduce.sh refits # Fig. S1c and Table S7 
```

### Fit a new dictionary

To fit a new single-mouse dictionary with Julia after preparing the data, run

```bash
bash fit.sh single --output out/new_single_fit
```

For CalMS21, `bash fit.sh loso` fits one dictionary per held-out session, `consensus` combines those dictionaries into F₃₀, and `infer` estimates each session's coefficients for a fixed dictionary. Run `bash fit.sh --help` for the arguments. 

### Keypoint-MoSeq model fitting [keypoint-MoSeq fitting instructions](kpms/README.md#fit-keypoint-moseq-from-scratch).

## Licence

The Python code uses the MIT licence. The Julia code uses GPL-3.0-or-later and includes Sai Koukuntla's [dLDS](https://github.com/saikoukunt/dLDS).
The fitted dictionaries and coefficients use CC-BY-4.0. See the [licence terms](LICENSE) and [citation information](CITATION.cff).
