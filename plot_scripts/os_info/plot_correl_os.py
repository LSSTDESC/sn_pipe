#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 09:51:01 2026

@author: philippe.gris@clermont.in2p3.fr
"""
from optparse import OptionParser
from sn_plotter_os_info.os_info_util import load_sel_dust,get_df_diff
import pandas as pd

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

def load_sn_datas(dataDir, dbNames):
    """
    Function to load SN datas

    Parameters
    ----------
    dataDir : str
        data dir.
    dbNames : list(str)
        List of OS to consider.

    Returns
    -------
    df : TYPE
        DESCRIPTION.

    """
    
    
    df = pd.DataFrame()
    
    for dbName in dbNames:
        dfa = load_sn_data(dataDir, dbName)
        df = pd.concat((df,dfa))
        
    return df
    
    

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

opts, args = parser.parse_args()

pixelDir = opts.pixelDir
snDir = opts.snDir
dbNames = opts.dbNames.split('/')
nside = opts.nside
fields = opts.fields.split(',')
fieldType = opts.fieldType
ebvofMW_max = opts.ebvofMW_max
print(dbNames)

#load pixel data
df_pixel = load_sel_dust(pixelDir,set(dbNames),fields,fieldType,
                   nside=nside,ebvofMW_max=ebvofMW_max)
#get the diff
thevar = 'nvisits_u'
seasonl = range(1,11)
seasons = dict(zip(dbNames,[1,1]))

df_pix_diff,dbName,dbName_pl,newvar = get_df_diff(df_pixel,dbNames,seasons,thevar)

print(df_pix_diff)

#load sn_data
df_sn = load_sn_datas(snDir, dbNames)

print(df_sn)