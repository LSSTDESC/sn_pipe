#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 10:19:22 2026

@author: philippe.gris@clermont.in2p3.fr
"""
from optparse import OptionParser
import pandas as pd
from sn_plotter_os_info.os_info_util import load_sel_dust,slices_analysis
from sn_tools.sn_utils import multiproc
#import matplotlib.pyplot as plt
import numpy as np
import healpy as hp
from sn_plotter_os_info import plt


def correct_year_frac(sel):
    """
    rounding year frac

    Parameters
    ----------
    sel : pandas df
        Data to process.

    Returns
    -------
    sel : pandas df
        Output data.

    """
    
    if 'year_frac' in sel.columns:
        sel['year_frac'] -= 1
        sel['year'] = sel['year'].astype(float)
        sel = sel.round({'year':1,'year_frac':1})
    
    return sel
    
def sel_years(sel):
    """
    year selection

    Parameters
    ----------
    sel : pandas df
        Data to process.

    Returns
    -------
    sel : pandas df
        Data to process.

    """
    
    if 'year_frac' in sel.columns:
        #tag_hotspot(sel)

        #plot_nvisits_cumsum(sel)

        #remove hot spots
        print(sel[['year_frac','year']])

        idx = sel['year_frac'] == sel['year']
        sel = sel[idx]
        
    return sel

def nvisits_survey(grp,timescale='year'):
    """
    total number of visits

    Parameters
    ----------
    grp : pandas df
        Data to process.
    timescale : str, optional
        time scale. The default is 'year'.

    Returns
    -------
    res : TYPE
        DESCRIPTION.

    """
    
    nvisits = [grp['nvisits'].sum()]
    
    res = pd.DataFrame(nvisits,columns=['nvisits_10yrs'])
    
    return res

def nvisits_multiproc(dbNames,params,j=0,output_q=None):
    """
    nvisits estimation using multiprocessing

    Parameters
    ----------
    dbNames : list(str)
        list of OS to process.
    params : dict
        parameters.
    j : int, optional
        internal int for multiprocessing. The default is 0.
    output_q : multiprocessing queue, optional
        where to store the data. The default is None.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    
    data = params['data']
    
    idx = data['dbName'].isin(dbNames)
    
    sel = data[idx]
    
    cols = ['dbName','healpixID']
    res = sel.groupby(cols).apply(lambda x:nvisits_survey(x),
                                 include_groups=False).reset_index()
    
    if output_q is not None:
        return output_q.put({j: res})
    else:
        return res
    
def stat(grp,col='nvisits_10yrs'):
    """
    Function to grab some stat

    Parameters
    ----------
    grp : pandas df
        Data to process.
    col : str, optional
        column for the stat. The default is 'nvisits_10yrs'.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    dd = {}
    
    dd['{}_mean'.format(col)] = [grp[col].mean()]
    dd['{}_std'.format(col)] = [grp[col].std()]
    dd['{}_med'.format(col)] = [grp[col].median()]
    
    return pd.DataFrame.from_dict(dd)

def plot_vs(data,varx,legx,vary,legy,errvary):
    """
    plot function

    Parameters
    ----------
    data : pandas df
        Data to plot.
    varx : str
        x-axis variable.
    legx : str
        x-axis legend.
    vary : str
        y-axis variable.
    legy : str
        y-axis legend.
    errvary : str
        y-axis err variable.

    Returns
    -------
    None.

    """
    
    
    fig, ax = plt.subplots(figsize=(14,10))
    fig.subplots_adjust(top=0.99,bottom=0.17)
    
    yerr='None'
    
    if errvary!='':
        yerr = data[errvary]
        
    ax.errorbar(data[varx],data[vary],yerr=yerr,color='k',marker='o')
    
    
    if legx != '':
        ax.set_xlabel(legx)
    else:
        #ax.tick_params(axis='x', labelrotation=20., labelsize=12)
        plt.setp(ax.get_xticklabels(), rotation=30,ha="right", 
                 rotation_mode="anchor", fontsize=12)

    if legy != '':
        ax.set_ylabel(legy)
        
    ax.grid(visible=True)
    
def plot_nvisits(df):
    """
    Function to plot the number of visits after 10 yrs

    Parameters
    ----------
    df : pandas df
        Data to plot.

    Returns
    -------
    None.

    """
    
    res = df.groupby(['dbName']).apply(lambda x:stat(x),
                                        include_groups=False).reset_index()
    res['dbName_red'] = res['dbName'].str.split('_v5.3.7').str.get(0)
    
    plot_vs(res,'dbName_red','','nvisits_10yrs_mean',
            '$N_{visits}$ [10 yrs]','nvisits_10yrs_std')

        
def plot_dec_slices_db(df,dbName='baseline_v5.3.7_10yrs',
                       year=1,
                       bins=np.arange(-80,30,2)):
    """
    function to plot histo for dec slices

    Parameters
    ----------
    df : pandas df
        Data to process.
    dbName : str, optional
        OS of interest. The default is 'baseline_v5.3.7_10yrs'.
    year : int, optional
        year to plot. The default is 1.
    bins : array(float), optional
        bins for the slices. The default is np.arange(-80,30,2).

    Returns
    -------
    None.

    """
    
    idx = df['dbName'] == dbName
    idx &= df['year'] == year
    #df['density'] = df['nvisits']/pixSize
    
    group = df.groupby(pd.cut(df['pixDec'], bins),observed=False)
   
    for name,gr in group:
        fig, ax = plt.subplots()
        fig.suptitle(name)
        ax.hist(gr['density'],histtype='step',bins=40)
        
        plt.show()
   
def survey_spikes(grp,thresh=20,varx='diff_std_density'):
    """
    Function to estimate spikes

    Parameters
    ----------
    grp : pandas df
        Data to process.
    thresh : float, optional
        selection value for spikes. The default is 20.
    varx : str, optional
        col to consider. The default is 'diff_std_density'.

    Returns
    -------
    pandas df
        The result.

    """
    
    dd = {}
    idx = np.abs(grp[varx]) >= thresh
    
    dd['nspikes'] = [len(grp[idx])]
    
    return pd.DataFrame.from_dict(dd)
    
parser = OptionParser(description='Script to plot pixel level OS infos')

parser.add_option('--dbList', type=str, default='list_db.csv',
                  help='dbName to process [%default]')
parser.add_option('--dbDir', type=str, default='../wfd_pixels_nov2026',
                  help='dbDir of the OS to process [%default]')
parser.add_option('--nside', type=int, default=64,
                  help='healpix nside parameter [%default]')
parser.add_option('--ebvofMW_max', type=float, default=0.25,
                  help='E(B-V) max [%default]')
parser.add_option('--nproc', type=int, default=8,
                  help='nproc for multiprocessing [%default]')
parser.add_option('--plots', type=str, default='nvisits_10yrs,\
                  slices_db,slices_summary',
                  help='plots to display [%default]')
parser.add_option('--config', type=str,
                  default='config_ana_selplot_fbs_5.3_nov2026.csv',
                  help='plots to display [%default]')

opts, args = parser.parse_args()

dbDir = opts.dbDir
dbList = opts.dbList
nside = opts.nside
ebvofMW_max = opts.ebvofMW_max
nproc = opts.nproc
plots = opts.plots.split(',')
config = opts.config

pixSize = hp.nside2pixarea(nside, degrees=True)

dbNames = pd.read_csv(dbList,comment='#')['dbName'].to_list()

df = load_sel_dust(dbDir, dbNames, 'WFD','WFD',nside=nside,
                   ebvofMW_max=ebvofMW_max)
idx = df['year'] <= 10
idx &= df['year'] >=1
#remove hot spots per year
#idx &= df['nvisits'] <= 400
#idx &= df['cadence'] <= 4

df = df[idx]
#select years only
df = correct_year_frac(df)
df = sel_years(df)

df['density'] = df['nvisits']/pixSize

#print(df.columns)

"""
cols = ['dbName','healpixID']
nvisits = df.groupby(cols).apply(lambda x:nvisits_survey(x),
                                 include_groups=False).reset_index()
"""
params = {}
params['data'] = df

nvisits = multiproc(df['dbName'].unique(),
                    params,nvisits_multiproc,nproc=nproc)
cols = ['dbName','healpixID']
df = df.merge(nvisits,left_on=cols,right_on=cols)



#select pixels with at 400<nvisits_10yrs < 1200

idx = df['nvisits_10yrs'] >= 600
idx &= df['nvisits_10yrs'] <= 1200
idx &= df['nvisits'] <= 200
#idx &= df['year'] == 9
"""
fig, ax = plt.subplots()

ax.hist(df['nvisits'],histtype='step',bins=30)

plt.show()
"""

df = df[idx]

if 'nvisits_10yrs' in plots:
    plot_nvisits(df)

col = 'nvisits'
varsum = [col]
for b in 'ugrizy':
    varsum.append('{}_{}'.format(col,b))
varsum.append('density')

#slices_analysis
slices_analysis(df,plots,config,varsum)
    
if len(plots) > 0:
    plt.show()