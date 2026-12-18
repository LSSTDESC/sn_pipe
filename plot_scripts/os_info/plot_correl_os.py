#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 09:51:01 2026

@author: philippe.gris@clermont.in2p3.fr
"""
from optparse import OptionParser
from sn_plotter_os_info.os_info_util import load_sel_dust,get_df_diff
from sn_plotter_os_info.os_info_util import correct_year_frac,sel_years
import pandas as pd
import matplotlib.pyplot as plt
import healpy as hp

def load_sn_data(dataDir,dbName):
    """
    Function to load SN data

    Parameters
    ----------
    dataDir : str
        Data dir.
    dbName : str
        os to consider.

    Returns
    -------
    df : pandas df
        Loaded data.

    """
    
    path = '{}/{}/nsn_wfd.hdf5'.format(dataDir,dbName)
    
    df = pd.read_hdf(path)
    
    return df

def load_sn_datas(dataDir, dbNames,nside=64):
    """
    Function to load SN datas

    Parameters
    ----------
    dataDir : str
        data dir.
    dbNames : list(str)
        List of OS to consider.
    nside: int, optional.
      healpix parameter. The default is 64.

    Returns
    -------
    df : TYPE
        DESCRIPTION.

    """
    
    
    df = pd.DataFrame()
    
    for dbName in dbNames:
        dfa = load_sn_data(dataDir, dbName)
        df = pd.concat((df,dfa))
        
    healpixID = df['healpixID'].unique()
    
    coordpix = hp.pix2ang(nside, healpixID, nest=True, lonlat=True)

    map_pixel = pd.DataFrame(healpixID, columns=['healpixID'])
    map_pixel['pixRA'] = coordpix[0]
    map_pixel['pixDec'] = coordpix[1]
    
    df = df.merge(map_pixel,left_on=['healpixID'],right_on=['healpixID'])
    
    return df
 
def nvisits_10yrs(sel):
    
    ccols = ['healpixID','dbName']
    selb = sel.groupby(ccols)['nvisits'].sum().reset_index()    
    selb = selb.rename(columns={'nvisits':'nvisits_10yrs'})
    sel = sel.merge(selb,left_on=ccols,right_on=ccols)

    return sel
    
def plot_histos(df,vara,varb,varc):
    
    bins=50
    fig, ax = plt.subplots(nrows=2)
    
    ax[0].hist(df[vara],bins=bins,histtype='step')
    ax[0].hist(df[varb],bins=bins,histtype='step')
    
    ax[1].hist(df[varc],bins=bins,histtype='step')
    
    plt.show()
   
def plot_pix(data,varx='pixRA',vary='pixDec',hpix=[]):
    
    fig, ax = plt.subplots()
    
    ax.plot(data[varx],data[vary],'k*')
    
    print('kkkkk',hpix)
    if hpix:
        idx = data['healpixID'].isin(hpix)
        sel = data[idx]
        print('test',len(sel))
        ax.plot(sel[varx],sel[vary],'ro')
    

parser = OptionParser(description='Script to compare OS  - pixel level')

parser.add_option('--pixelDir', type=str, default='../wfd_pixels_nov2026',
                  help='pixel data dir[%default]')
parser.add_option('--snDir', type=str, default='../sn_wfd_prod_5.3_nov2026',
                  help='sn data dir [%default]')
parser.add_option('--dbNames', type=str, 
                  default='baseline_v5.3.7_10yrs/dstb_nfp_v5.3.7_10yrs',
                  help='dbNames to process [%default]')
parser.add_option('--nside', type=int, default=64,
                  help='healpix nside parameter [%default]')
parser.add_option('--fields', type=str,
                  default='WFD',
                  help='fields to process [%default]')
parser.add_option('--fieldType', type=str,
                  default='WFD',
                  help='type of field to process (DD/WFD) [%default]')
parser.add_option('--ebvofMW_max', type=float,
                  default=0.25,
                  help='max E(B-V) [%default]')
parser.add_option('--nvisits_10yrs_max', type=int,
                  default=1200,
                  help='max nvisits after 10 yrs (to remove hot spots) [%default]')
parser.add_option('--nvisits_10yrs_min', type=int,
                  default=600,
                  help='min nvisits after 10 yrs  [%default]')
parser.add_option('--timescale', type=str,
                  default='year',
                  help='time scale for the plots (year/season) [%default]')

opts, args = parser.parse_args()

pixelDir = opts.pixelDir
snDir = opts.snDir
dbNames = opts.dbNames.split('/')
nside = opts.nside
fields = opts.fields.split(',')
fieldType = opts.fieldType
ebvofMW_max = opts.ebvofMW_max
nvisits_10yrs_max=opts.nvisits_10yrs_max
nvisits_10yrs_min=opts.nvisits_10yrs_min
timescale = opts.timescale

print(dbNames)

#load pixel data
df_pixel = load_sel_dust(pixelDir,set(dbNames),fields,fieldType,
                   nside=nside,ebvofMW_max=ebvofMW_max)


#remove summary season
idx = df_pixel[timescale] >0
idx &= df_pixel[timescale] < 12
idx &= df_pixel['cadence'] > 0.

df_pixel = df_pixel[idx]
print(df_pixel['year'].unique(),len(df_pixel))

sel = correct_year_frac(df_pixel)

df_pixel = sel_years(sel)

#estimate nvisits_10yrs

df_pixel = nvisits_10yrs(df_pixel)

#select pixels

idx = df_pixel['nvisits_10yrs'] >= nvisits_10yrs_min
idx &= df_pixel['nvisits_10yrs'] <= nvisits_10yrs_max

df_pixel = df_pixel[idx]


#get the diff
thevar = 'nvisits_u'
seasonl = range(1,11)
seasons = dict(zip(dbNames,[1,1]))



df_pix_diff,dbName,dbName_pl,newvar = get_df_diff(df_pixel,dbNames,seasons,thevar)

print(df_pix_diff.columns)

"""
plot_histos(df_pix_diff,'{}_x'.format(thevar), 
            '{}_y'.format(thevar), newvar)
"""
idx = df_pix_diff[newvar]<=-15
selb = df_pix_diff[idx]
hpix = selb['healpixID'].to_list()

#load sn_data
df_sn = load_sn_datas(snDir, dbNames,nside=nside)

"""
plot_pix(df_sn,varx='pixRA',vary='pixDec',hpix=hpix)

plt.show()
print(df_sn)
"""
#select data in this pixels
idx = df_sn['year'] == 1
sel_sn_y = df_sn[idx]

resb = sel_sn_y.groupby(['dbName'])['nsn_cosmo'].sum()

print(resb)

idxb = sel_sn_y['healpixID'].isin(hpix)

sel_sn = sel_sn_y[idxb]

res = sel_sn.groupby(['dbName'])['nsn_cosmo'].sum()

print(res)