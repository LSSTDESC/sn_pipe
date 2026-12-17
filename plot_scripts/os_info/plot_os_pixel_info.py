#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 13 16:42:18 2025

@author: philippe.gris@clermont.in2p3.fr
"""
from optparse import OptionParser
import pandas as pd
import matplotlib.pyplot as plt
from sn_plotter_metrics.plot4metric import multiplot_dist
from sn_plotter_metrics.plot4metric import plotMollview_seasons
from sn_plotter_os_info.os_info_util import load_sel_dust
import numpy as np
import healpy as hp
#import glob


def plot_var_mean(datam, figtitle='', varx='season',
                  legx='season', vary='cadence',
                  legy='cadence [day]', plot_mean=True):
    """
    Function to make a plot and sumperimpose means

    Parameters
    ----------
    datam : pandas df
        Data to process.
    figtitle : str, optional
        figure title. The default is ''.
    varx : str, optional
        x-axis variable. The default is 'season'.
    legx : str, optional
        x-axis label. The default is 'season'.
    vary : str, optional
        y-axis variable. The default is 'cadence'.
    legy : str, optional
        y-axis label. The default is 'cadence [day]'.
    plot_mean : bool, optional
        To superimpose the <y>. The default is True.

    Returns
    -------
    None.

    """

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle(figtitle)

    idx = datam[vary] > 0
    data = datam[idx]

    ax.plot(data[varx], data[vary], 'k.', ms=8, mfc='None')

    if plot_mean:
        vv = data.groupby([varx])[vary].mean().reset_index()
        vvb = data.groupby([varx])[vary].std()
        vstd = f'{varx}_std'
        vv[vstd] = vvb.to_list()
        ax.errorbar(vv[varx], vv[vary],
                    yerr=vv[vstd], color='r')

    ax.set_xlabel(r'{}'.format(legx))
    ax.set_ylabel(r'{}'.format(legy))
    ax.set_ylim([0, None])
    ax.grid(visible=True)


def multiplot_season(sel, varx, legx, vary, legy):
    """
    plots of vary vs varx

    Parameters
    ----------
    sel : pandas df
        Data to plot.
    varx : str
        x-axis variable.
    legx : str
        x-axis legend.
    vary : str
        y-axis variable.
    legy : str
        y-axis legend.

    Returns
    -------
    None.

    """

    fields = sel['field'].unique()
    dbName = sel['dbName'].unique()[0]

    bands = 'ugrizy'
    for field in fields:
        idx = sel['field'] == field
        selb = sel[idx]
        figtitle = f'{dbName} - {field}'
        plot_var_mean(selb, figtitle=figtitle, varx=varx,
                      legx=legx, vary=vary, legy=legy)
        for b in bands:
            vvary = f'{vary}_{b}'
            figtitle = f'{dbName} - {field} - {b} band'
            plot_var_mean(selb, figtitle=figtitle, varx=varx,
                          legx=legx, vary=vvary, legy=legy)


def print_pixel_info(sel, healpixID):
    """
    Function to grab pixel info

    Parameters
    ----------
    sel : pandas df
        Data to process.
    healpixID : int
        healpix ID.

    Returns
    -------
    None.

    """

    idxb = sel['healpixID'] == healpixID
    selnc = sel[idxb]
    print(selnc[['healpixID', 'pixRA', 'pixDec', 'nvisits', 'cadence', 'season']])

def plot_survey_area(df,pixArea=0.5):
    """
    Function to plot nvisits vs survey area

    Parameters
    ----------
    df : pandas df
        Data to process.
    pixArea : float, optional
        pixel area. The default is 0.5.

    Returns
    -------
    None.

    """
    
    #get the ten years survey
    sel = df.groupby(['healpixID','dbName'])['nvisits'].sum().reset_index()
    
    rarea = []
    dbNames = sel['dbName'].unique()
    for dbName in dbNames:
        idx = sel['dbName'] == dbName
        selb=sel[idx]

        npixels = len(selb['healpixID'].unique())
        area = npixels*pixArea
        nvisits_med = selb['nvisits'].median()
        density = selb['nvisits'].sum()/area
        rarea.append((dbName,int(area),nvisits_med,density))
    
    res = pd.DataFrame(rarea,columns=['dbName',
                                     'survey_area','nvisits_med',
                                     'visit_density'])
    res['dbName_pl'] = res['dbName'].str.split('_v').str.get(0)
    fig, ax = plt.subplots(figsize=(12,8))
    
    mmarkers = ['o','s','P']*2
    ccolors = ['k','r','b','g','m','brown']
    
    mm = dict(zip(dbNames,mmarkers))
    colors = dict(zip(dbNames,ccolors))
    
    res = res.sort_values(by='nvisits_med',ascending=False)
    xvar = 'survey_area'
    yvar = 'nvisits_med'
    
    dbNames = res['dbName'].unique()
    for dbName in dbNames:
        idx = res['dbName'] == dbName
        selv = res[idx]
        #dbNameb= dbName.split('_10yrs')[0]
        dbNameb = selv['dbName_pl'].to_list()[0]
        ax.plot(selv[xvar],selv[yvar],
                marker=mm[dbName],color=colors[dbName],linestyle='None',
                label=dbNameb)
    
    ax.set_ylabel(r'$N_{visits}$ [10 yrs]')
    ax.set_xlabel(r'survey area [deg$^{2}$]')
    ax.grid(visible=True)
    
    ax.legend(loc=(0.1, 1.02), ncol=len(dbNames),fontsize=15,frameon=False)
    
def plot_mollviews(sel,dbNames,seasons,var_to_plot,nvisits_10yrs_min,
                   timescale='year',figDir='None',movieDir='None'):
    """
    Function to display Mollweid plots for a set of variavles

    Parameters
    ----------
    sel : TYPE
        DESCRIPTION.
    seasons : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """

    for vv in var_to_plot:
        plot_mollviews_db(sel,vv,dbNames,seasons,yleg=dict_leg[vv],
                          timescale=timescale,
                          figDir=figDir,movieDir=movieDir)
       
def plot_mollviews_db(sel,vv,dbNames,seasons,yleg='',timescale='year',
                      nvisits_10yrs_min=0,figDir='None',
                      movieDir='None'):
    """
    Function to display mollview plots for OS

    Parameters
    ----------
    sel : pandas df
        Data to plot.
    vv : str
        variable to plot.
    seasons : dict(list(int)) or dict(list(str))
        seasons to plot (defined per os).
    yleg : str, optional
        y-axis legend. The default is ''.
    timescale : str, optional
        Time scale to use. The default is 'year'.

    Returns
    -------
    None.

    """
    #check 10yrs survey and estimate data accordingly
    
    sel,seasons = get_10yrs(sel, seasons, vv)
    
    if vv.split('_')[0] =='nvisits':
        op = np.mean
        
    if vv.split('_')[0] =='cadence':
        op = np.median
    
    #dbNames = sel['dbName'].unique()
     
    numfig = 0
    
    for dbName in dbNames:
        idx = sel['dbName'] == dbName
        selb=sel[idx]
        
        rseasons = seasons[dbName]        
        if timescale == 'year_frac':
            rseasons = []
            for seas in seasons[dbName]:
                rr = np.arange(seas-1+0.1,seas+0.1,0.1)
                rseasons+= np.around(rr,2).tolist()
            
        outDirb = figDir
        if figDir != 'None':
            outDirb = '{}/{}'.format(figDir,dbName)
            checkDir(outDirb)
        dbName_pl = dbName.split('_v')[0]
        plotMollview_seasons(nside, selb, dbName_pl,
                             yvar=vv, yleg=dict_leg[vv],
                             op=op, seasons=rseasons,timescale=timescale,
                             outDir=outDirb,numfig=numfig)
        if movieDir != 'None':
            checkDir(movieDir)
            import os
            cmd = 'ffmpeg -r 1 -f image2 -s 1920x1080 -i {}/fig_%03d.png -vcodec libx264 -crf 25  -pix_fmt yuv420p {}/{}.mp4 -y'.format(
             outDirb, movieDir, dbName)
            os.system(cmd)
            
            
    ## add the diff
    
    if len(dbNames) ==2:
        
        """
        dd = {}
        for i,dbName in enumerate(dbNames):
            idxa = sel['dbName'] == dbName
            dd[i] = pd.DataFrame(sel[idxa])
            
        ddb = dd[0].merge(dd[1],left_on=['healpixID',timescale],
                          right_on=['healpixID',timescale])
        newvar = 'delta_{}'.format(vv)
        ddb[newvar] = ddb['{}_x'.format(vv)]-ddb['{}_y'.format(vv)]
        dbNa = ddb['dbName_x'].unique()[0]
        dbNb = ddb['dbName_y'].unique()[0]
        dbName = '{}-{}'.format(dbNa,dbNb)
        #ddb = ddb.fillna(0)
        #ddb[timescale] = '10 yr survey'
        print('test',ddb[timescale].unique())
        """
        seasons_a = seasons[dbNames[0]]
        seasons_b = seasons[dbNames[1]]
        
        nseasons = np.min([len(seasons_a),len(seasons_b)])
        
        seasons_ = {}

        for i in range(nseasons):
            seasons_[dbNames[0]] = seasons_a[i]
            seasons_[dbNames[1]] = seasons_b[i]
        
            seasons_p = '{}_{}'.format(seasons_a[i],seasons_b[i])
            
            ddb, dbName,dbName_pl,newvar =get_df_diff(sel,dbNames,seasons_,vv,timescale)
            plotMollview_seasons(nside, ddb, dbName_pl,
                                 yvar=newvar, yleg='$\Delta$ '+dict_leg[vv],
                                 op=op, seasons=[seasons_p],
                                 outDir=mollview_outDir,themin=np.min(ddb[newvar]))
        
def get_df_diff(sel,dbNames,seasons,vv,timescale='year'):
    """
    get the difference between two OS results

    Parameters
    ----------
    sel : pandas df
        Data to process.
    dbNames : list(str)
        OS to consider.
    seasons : list(int)
        Seasons.
    vv : str
        df variable to consider.
    timescale : str. Optional.
        time scale (year/season). The default is 'year'

    Returns
    -------
    ddb : pandas df
        output df.
    dbName : str
        the resulting dbName (dbNamea-dbN?ameb).
    newvar : str
        new var name in ddb.

    """
        
    dd = {}
    sel['dbName_pl'] = sel['dbName'].str.split('_v').str.get(0)
    print(sel[['dbName',timescale]])
    for i,dbName in enumerate(dbNames):
        idxa = sel['dbName'] == dbName
        idxa &= sel[timescale] == seasons[dbName]
        dd[i] = pd.DataFrame(sel[idxa])
        print('allllooooo',i,dbName,len(dd[i]),seasons[dbName])
      
    """
    ddb = dd[0].merge(dd[1],left_on=['healpixID',timescale],
                      right_on=['healpixID',timescale])
    """
    ddb = dd[0].merge(dd[1],left_on=['healpixID'],
                      right_on=['healpixID'])
    
    newvar = 'delta_{}'.format(vv)
    ddb[newvar] = ddb['{}_x'.format(vv)]-ddb['{}_y'.format(vv)]
    dbNa = ddb['dbName_x'].unique()[0]
    dbNb = ddb['dbName_y'].unique()[0]
    dbName = '{}-{}'.format(dbNa,dbNb)
    dbNa_pl = ddb['dbName_pl_x'].unique()[0]
    dbNb_pl = ddb['dbName_pl_y'].unique()[0]
    dbName_pl = '{}-{}'.format(dbNa_pl,dbNb_pl)
    vtimx = '{}_x'.format(timescale)
    vtimy = '{}_y'.format(timescale)
    ddb[vtimx] = ddb[vtimx].astype(str)
    ddb[vtimy] = ddb[vtimy].astype(str)
    ddb[timescale] = ddb[vtimx]+'_'+ddb[vtimy]
    
    return ddb,dbName,dbName_pl,newvar
    
    
def get_10yrs(sel,seasons,vv):
    """
    Estimate 10yrs data (Nvisits, cadence, ..)

    Parameters
    ----------
    sel : pandas df
        Data to process.
    seasons : dict
        seasons(vals) per OS(key).
    vv : str
        the var to estimate.

    Returns
    -------
    pandas df
        processed data.
    dict
        seasons.

    """
    
    seasb = {}
    selb = pd.DataFrame()
    ccols = ['healpixID','dbName']
    for key, vals in seasons.items():
        for sval in vals:
            if sval == '10yrs':
                if vv.split('_')[0] =='nvisits':
                    selb = sel.groupby(ccols)[vv].sum().reset_index()
                if vv.split('_')[0] =='cadence':
                    idx = sel[vv] < 30
                    idx &= sel[vv] > 0
                    selb = sel[idx].groupby(ccols)[vv].median().reset_index()
            
                #sel[timescale] = '10 yr survey'
                #seasons = ['10 yr survey']
                selb[timescale] = '10yrs'
                seasb[key] = ['10yrs']
        
    if not seasb:
        return sel, seasons
    else:
        return selb, seasb

def get_10yrs_histo(df,seasons,vv,timescale='year'):
    """
    get 10yrs for histos

    Parameters
    ----------
    df : pandas df
        Data to process.
    seasons : dict
        key: OS; vals: seasons.
    vv : str
        variable to consider.
    timescale : str. Optional
        time scale to use (year/season). The default is 'year'

    Returns
    -------
    pandas df
        Data.
    seasons : dict
        key=OS, vals=seasons

    """

    dfb = pd.DataFrame()
    ccols = ['healpixID','dbName']
    for key, vals in seasons.items():
        for sval in vals:
            if sval == '10yrs':
                if vv.split('_')[0] == 'nvisits':
                    dfb = df.groupby(ccols)[hist_var].sum().reset_index()
                if vv == 'nvisits_night' or vv =='ebvofMW':
                    dfb = df.groupby(ccols)[hist_var].mean().reset_index()
                if vv.split('_')[0] == 'cadence':
                    idx= df[vv]<=30
                    idx &= df[vv]>0
                    dfb = df[idx]
                    dfb = dfb.groupby(ccols)[hist_var].median().reset_index()    
                dfb[timescale] = '10yrs'
    if len(dfb) > 0:
        return dfb,seasons
    else:
        return df,seasons

def high_nvisits_pixels(sel,varx='nvisits',
                        thresh_10yrs=2000,
                        thresh_year=200):
    """
    Function to grab the list of hot pixels

    Parameters
    ----------
    sel : pandas df
        Data to process.
    varx : str, optional
        x-axis variable. The default is 'nvisits'.
    thresh_10yrs : int, optional
        max number of visits for ten years. The default is 2000.
    thresh_year: int, optional.
        max number of visits per year. The default is 200.

    Returns
    -------
    selpix : list(int)
        list of healpixIDs.

    """
    
    idx = sel['nvisits'] <= thresh_year
    sel = sel[idx]
    
    sel = sel.groupby(['healpixID','dbName'])[varx].sum().reset_index()
    
   
    idx = sel[varx] >= thresh_10yrs
    selpix = sel[idx]['healpixID'].unique().tolist()
 
    return selpix
    

def plot_histos(hist_var,df,dbNames,seasons,timescale='year'):
    """
    Function to plot histograms of data

    Parameters
    ----------
    hist_var : list(str)
        List of variables to plot.
    df : pandas df
        Data to plot.
    dbNames: list(str)
       list of OS to plot
    seasons : dict(list(int)) or dict(list(str))
        seasons to plot - defined per OS.
    timescale : str, optional
        Time scale to use. The default is 'year'.
    Returns
    -------
    None.

    """
    ccols = ['r','k','b']
    lls = ['solid','dashed','dotted']
    
    #dbNames = df['dbName'].unique().tolist()
    colors = dict(zip(dbNames,ccols[0:len(dbNames)]))
    ls = dict(zip(dbNames,lls[0:len(dbNames)]))
    
    for vv in hist_var:
            fig, ax = plt.subplots(figsize=(12,8))
            dfb,seasons = get_10yrs_histo(df, seasons, vv,timescale)
            outName = ''
            """
            if histo_outDir != 'None':
                outName = 'hist_{}_{}'.format(vv,seasons)
             """   
            for dbName in dbNames:
                seasons_p = seasons[dbName]
                
                for seas in seasons_p:
                    idx = dfb['dbName'] == dbName
                    idx &= dfb[timescale] == seas
                    sel = dfb[idx]
                    dbName_pl = dbName.split('_v')[0]
                    if seas != '10yrs':
                        label = '{} - Y{}'.format(dbName_pl,seas)
                    else:
                        label = '{} - {}'.format(dbName_pl,seas)
                    plot_histo_single(sel,vv,fig=fig,ax=ax,label=label,
                                      color=colors[dbName],ls=ls[dbName])
                    
            ax.set_xlabel(r'{}'.format(dict_leg[vv]))
            ax.set_ylabel(r'Number of entries')
            ax.grid(visible=True)
            ax.set_xlim([0., None])
            ax.legend(fontsize=15,frameon=False)    
            if len(dbNames) == 2:
                plot_diff_histo(dfb,dbNames,seasons,vv)
   
def plot_diff_histo(sel,dbNames,seasons,vv):
    """
    plot the diff between two pixel-to-pixel configs

    Parameters
    ----------
    sel : pandas df
        Data to process.
    dbNames : lit(str)
        OS to consider.
    seasons : dict
        key: OS, vals=seasons.
    vv : str
        variable to consider.

    Returns
    -------
    None.

    """
    
    #grab differences
    seasons_a = seasons[dbNames[0]]
    seasons_b = seasons[dbNames[1]]
        
    nseasons = np.min([len(seasons_a),len(seasons_b)])
        
    seasons_ = {}

    for i in range(nseasons):
        seasons_[dbNames[0]] = seasons_a[i]
        seasons_[dbNames[1]] = seasons_b[i]
    
        ddb, dbName,dbName_pl,newvar=get_df_diff(sel,dbNames,seasons_,vv,timescale)
    
        fig, ax = plt.subplots(figsize=(12,8))
        
        if seasons_a[i] == seasons_b[i]:
            seasons_p = seasons_a[i]
            if seasons_a[i] != '10yrs':
                seasons_p = 'Y{}'.format(seasons_a[i])
            
        else:
            if seasons_a[i] != '10yrs':
                seasons_p = 'Y{}-Y{}'.format(seasons_a[i],seasons_b[i])
            else:
                seasons_p = '{}-{}'.format(seasons_a[i],seasons_b[i])
        
        figtit = '{} \n {}'.format(dbName_pl,seasons_p)
        plot_histo_single(ddb,newvar,fig=fig,ax=ax,figtit=figtit)
    
        ax.grid(visible=True)
        tt = '$\Delta$'+'{}'.format(dict_leg[vv])
        ax.set_xlabel(r'{}'.format(tt))
        ax.set_ylabel(r'Number of Entries')
    
"""
plot_histos_db(df,vv,figtit='10 years',outDir=histo_outDir,
                   outName=outName)
    
else:
    for seas in seasons:
        idx = df[timescale] == seas
        sel = df[idx]
        outName = ''
        if histo_outDir != 'None':
            outName = 'hist_{}_{}'.format(vv,seas)
        plot_histos_db(sel,vv,figtit='year {}'.format(seas),
                       outDir=histo_outDir,outName=outName)
""" 
     
def plot_histo_single(df,vv,fig=None,ax=None,label='',
                      color='k',ls='solid',bins=50,figtit=''):
    """
    plot single histo

    Parameters
    ----------
    df : pandas df
        Data to plot.
    vv : str
        variable to plot.
    fig : matplotlib figure, optional
        figure for the plot. The default is None.
    ax : matplotlib axis, optional
        axis for the plot. The default is None.
    label : str, optional
        plot label. The default is ''.
    color : str, optional
        plot color. The default is 'k'.
    ls : str, optional
        plot linestyle. The default is 'solid'.
    bins : int, optional
        binning. The default is 50.
    figtit : str, optional
        Figure title. The default is ''.

    Returns
    -------
    None.

    """

    if fig is None:
        fig, ax = plt.subplots(figsize=(12, 8))
    
    if figtit != '':
        fig.suptitle(r'{}'.format(figtit))  
    ax.hist(df[vv],histtype='step',bins=bins,label=label,color=color,linestyle=ls)

               
        
def plot_histos_db(df,varx,fig=None,ax=None,figtit='',outDir='None',outName=''):
    """
    Function to plot histos for OS

    Parameters
    ----------
    df : pandas df
        Data to plot.
    varx : str
        x-axis variable.
    fig : matplotlib figure, optional
        Figure for the plot. The default is None.
    ax : matplotlib axis, optional
        axis for the plot. The default is None.
    figtit : str, optional
        figure title. The default is ''.

    Returns
    -------
    None.

    """
    
    ccols = ['r','k','b']
    lls = ['solid','dashed','dotted']
    
    dbNames = df['dbName'].unique().tolist()
    colors = dict(zip(dbNames,ccols[0:len(dbNames)]))
    ls = dict(zip(dbNames,lls[0:len(dbNames)]))
    
    if fig is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    if figtit != '':
        fig.suptitle(figtit)
        
    d_df = {}
    for dbName in dbNames:
           idx = df['dbName'] == dbName
           sel = df[idx]
           if len(dbNames) == 2:
               d_df[dbName] = sel
           ax.hist(sel[varx], histtype='step', 
                   bins=100,label=dbName,
                   linestyle=ls[dbName],color=colors[dbName])
    
    ax.set_xlabel(r'{}'.format(dict_leg[varx]))
    ax.set_ylabel(r'Number of entries')
    ax.grid(visible=True)
    ax.set_xlim([0., None])
    ax.legend(fontsize=15,frameon=False)
    
    #save the plot here
    if outName!= '':
        plt.savefig('{}/{}.png'.format(outDir,outName))
    
    #plot the diff here
    
    if len(dbNames) == 2:
        dba = dbNames[0]
        dbb = dbNames[1]  
        df_m = d_df[dba].merge(d_df[dbb],
                                  left_on=['healpixID'],
                                  right_on=['healpixID'])
        newvar = 'diff_{}'.format(varx) 
        df_m[newvar] = df_m['{}_x'.format(varx)]-df_m['{}_y'.format(varx)]  
        dbNa = df_m['dbName_x'].unique()[0]
        dbNb = df_m['dbName_y'].unique()[0]
        dbName = '{}-{}'.format(dbNa,dbNb)
        figb, axb = plt.subplots(figsize=(12, 8))
        if figtit != '':
            figtit += '\n '+dbName
            figb.suptitle(figtit)
        axb.hist(df_m[newvar], histtype='step', 
                   bins=50,
                   linestyle='solid',color='k')
        axb.grid(visible=True)
        xlab = '$\Delta$'+'{}'.format(dict_leg[varx])
        axb.set_xlabel(r'{}'.format(xlab))
        axb.set_ylabel(r'Number of entries')
        
        print('med diff',newvar,df_m[newvar].median(),
              df_m[newvar].mean(),df_m[newvar].std())
        if outName != '':
            plt.savefig('{}/diff_{}.png'.format(outDir,outName))
            
def plot_vs(df,xvar,yvar,seasons,timescale='year'):
    """
    Function to plot histograms of data

    Parameters
    ----------
    hist_var : list(str)
        List of variables to plot.
    df : pandas df
        Data to plot.
    seasons : list(int) or list(str)
        seasons to plot.
    timescale : str, optional
        Time scale to use. The default is 'year'.
    Returns
    -------
    None.

    """
    
    if seasons == '10yrs':
        if xvar.split('_')[0] == 'nvisits':
            df = df.groupby(['healpixID','dbName','ebvofMW'])[xvar].sum().reset_index()
            idx = df['nvisits'] >= 500
            df = df[idx]
        figtit = '10 yrs'
    plot_vs_db(df,xvar,yvar,figtit=figtit)
    
def plot_vs_db(df,varx,vary,fig=None,ax=None,figtit='',outDir='None',outName=''):
    """
    Function to plot histos for OS

    Parameters
    ----------
    df : pandas df
        Data to plot.
    varx : str
        x-axis variable.
    fig : matplotlib figure, optional
        Figure for the plot. The default is None.
    ax : matplotlib axis, optional
        axis for the plot. The default is None.
    figtit : str, optional
        figure title. The default is ''.

    Returns
    -------
    None.

    """
    
    ccols = ['r','k','b']
    lls = ['solid','dashed','dotted']
    
    dbNames = df['dbName'].unique().tolist()
    colors = dict(zip(dbNames,ccols[0:len(dbNames)]))
    ls = dict(zip(dbNames,lls[0:len(dbNames)]))
    
    if fig is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    if figtit != '':
        fig.suptitle(figtit)
        
    d_df = {}
    for dbName in dbNames:
           idx = df['dbName'] == dbName
           sel = df[idx]
           if len(dbNames) == 2:
               d_df[dbName] = sel
           ax.plot(sel[varx], sel[vary],label=dbName,
                   linestyle='None',color=colors[dbName],
                   marker='o',mfc='None',markersize=10)
    
    ax.set_xlabel(r'{}'.format(dict_leg[varx]))
    ax.set_ylabel(r'Number of entries')
    ax.grid(visible=True)
    ax.set_xlim([0., None])
    ax.legend(fontsize=15,frameon=False)
    
    #save the plot here
    if outName!= '':
        plt.savefig('{}/{}.png'.format(outDir,outName))
    
    #plot the diff here
    
    if len(dbNames) == 2:
        dba = dbNames[0]
        dbb = dbNames[1]  
        df_m = d_df[dba].merge(d_df[dbb],
                                  left_on=['healpixID','ebvofMW'],
                                  right_on=['healpixID','ebvofMW'])
        newvar = 'diff_{}'.format(varx) 
        df_m[newvar] = df_m['{}_x'.format(varx)]-df_m['{}_y'.format(varx)]  
        dbNa = df_m['dbName_x'].unique()[0]
        dbNb = df_m['dbName_y'].unique()[0]
        dbName = '{}-{}'.format(dbNa,dbNb)
        figb, axb = plt.subplots(figsize=(12, 8))
        if figtit != '':
            figtit += '\n '+dbName
            figb.suptitle(figtit)
        axb.plot(df_m[newvar],df_m[vary],
                   linestyle='None',color='k',marker='o')
        axb.grid(visible=True)
        xlab = '$\Delta$'+'{}'.format(dict_leg[varx])
        axb.set_xlabel(r'{}'.format(xlab))
        axb.set_ylabel(r'Number of entries')
        
        if outName != '':
            plt.savefig('{}/diff_{}.png'.format(outDir,outName))    
   
    
def plot_nvisits_cumsum(sel,varx='nvisits'):
    """
    Function to plot nvisits cumsum

    Parameters
    ----------
    sel : pandas df
        Data to process.
    varx : str, optional
        x-axis variable. The default is 'nvisits'.

    Returns
    -------
    None.

    """
    
    dbNames = sel['dbName'].unique()
    
    #nvisits full survey
    
    ddb = sel.groupby(['dbName','healpixID'])[varx].sum().reset_index()
    
    fig, ax = plt.subplots()
    for dbName in dbNames:
        idx = ddb['dbName'] == dbName
        selb = ddb[idx]
        selb = selb.sort_values(by=[varx])
        nv = selb[varx].sum()
        ax.plot(selb[varx],selb[varx].cumsum()/nv)
        #ax.hist(sel)
        
    plt.show()
    
    
def tag_hotspot(df,ra=224,dec=-29,width=20.,varx='nvisits'):
    """
    Tag hotspot

    Parameters
    ----------
    df : pandas df
        Data to process.
    ra : float, optional
        RA value. The default is 224.
    dec : float, optional
        Dec value. The default is -29.
    width : float, optional
        stripe width. The default is 20..
    varx : str, optional
        variable to consider. The default is 'nvisits'.

    Returns
    -------
    None.

    """
    
    sel = df.groupby(['dbName','healpixID','pixRA','pixDec'])[varx].sum().reset_index()
    
    print(sel[['pixRA','pixDec']])
    idx = sel['pixRA'] >= ra-width
    print(len(sel[idx]),ra-width,ra+width)
    idx &= sel['pixRA'] <= ra+width
    idx &= sel['pixDec'] >= dec-width
    idx &= sel['pixDec'] <= dec+width
    
    sel = sel[idx]
    
    
    dbNames = sel['dbName'].unique()
    
    fig, ax = plt.subplots()
    
    for dbName in dbNames:
        idx = sel['dbName'] == dbName
        selb = sel[idx]
        
        ax.hist(selb[varx],histtype='step')
        
    plt.show()
    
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

def get_season(seasons):
    """
    Function to grab seasons

    Parameters
    ----------
    seasons : str
        to decode.

    Returns
    -------
    seasons : list(int)
        list of seasons.

    """
    
    if '-' in seasons:
        cad_brk = seasons.split('-')
        seasons = list(range(int(cad_brk[0]), int(cad_brk[1])+1))
    else:
        if ',' in seasons:
            seasons = list(map(int, seasons.split(',')))
        else:
            if seasons != '10yrs':
                seasons = [int(seasons)]
            else:
                seasons = ['10yrs']
    return seasons
    
parser = OptionParser(description='Script to plot pixel level OS infos')

parser.add_option('--dbName', type=str, default='test_newb',
                  help='dbName to process [%default]')
parser.add_option('--dbDir', type=str, default='../test_metric',
                  help='dbDir of the OS to process [%default]')
parser.add_option('--nside', type=int, default=128,
                  help='healpix nside parameter [%default]')
parser.add_option('--plots', type=str,
                  default='gen_plots,mollview,hist,survey_area',
                  help='plots to show [%default]')
parser.add_option('--seasons', type=str,
                  default='1-5',
                  help='seasons to show [%default]')
parser.add_option('--fields', type=str,
                  default='COSMOS,XMM-LSS,CDFS,ELAISS1,EDFS_a,EDFS_b',
                  help='fields to show [%default]')
parser.add_option('--fieldType', type=str,
                  default='DD',
                  help='type of field to process (DD/WFD) [%default]')
parser.add_option('--timescale', type=str,
                  default='year',
                  help='time scale for the plots (year/season) [%default]')
parser.add_option('--mollview_var', type=str,
                  default='cadence,nvisits',
                  help='var to plot in Mollview [%default]')
parser.add_option('--gen_var', type=str,
                  default='cadence_year,nvisits_year,cadence_dist,nvisits_dist',
                  help='gen var to plot [%default]')
parser.add_option('--hist_var', type=str,
                  default='nvisits_10yrs,cadence_year',
                  help='hist var to plot [%default]')
parser.add_option('--mollview_outDir', type=str,
                  default='None',
                  help='output dir for mollview figures [%default]')
parser.add_option('--histo_outDir', type=str,
                  default='None',
                  help='output dir for histograms [%default]')
parser.add_option('--nvisits_10yrs_max', type=int,
                  default=1200,
                  help='max nvisits after 10 yrs (to remove hot spots) [%default]')
parser.add_option('--nvisits_10yrs_min', type=int,
                  default=0,
                  help='min nvisits after 10 yrs  [%default]')
parser.add_option('--nvisits_year_max', type=int,
                  default=175,
                  help='max nvisits per yixel/year  [%default]')
parser.add_option('--ebvofMW_max', type=float,
                  default=0.25,
                  help='max E(B-V) [%default]')
parser.add_option('--show_plot', type=int,
                  default=1,
                  help='to display the plots [%default]')
parser.add_option('--year_frac', type=int,
                  default=0,
                  help='to display the plots [%default]')
parser.add_option('--movie', type=int,
                  default=0,
                  help='to make a movie (Mollweid) [%default]')
parser.add_option('--mollFigDir', type=str,
                  default='None',
                  help='Mollweid fig dir[%default]')
parser.add_option('--movieDir', type=str,
                  default='None',
                  help='movie dir[%default]')

opts, args = parser.parse_args()

dbDir = opts.dbDir
dbNames = opts.dbName.split('/')
nside = opts.nside
plots = opts.plots.split(',')
mollview_var = opts.mollview_var.split(',')
gen_var = opts.gen_var.split(',')
seasons_v = opts.seasons.split('/')
hist_var = opts.hist_var.split(',')
fields = opts.fields.split(',')
fieldType = opts.fieldType
timescale = opts.timescale
mollview_outDir = opts.mollview_outDir
histo_outDir = opts.histo_outDir
nvisits_10yrs_min=opts.nvisits_10yrs_min
nvisits_10yrs_max=opts.nvisits_10yrs_max
nvisits_year_max = opts.nvisits_year_max
show_plot = opts.show_plot
ebvofMW_max = opts.ebvofMW_max
year_frac = opts.year_frac
movieDir = opts.movieDir

#build the season dict per OS here

seasons = {}
for i,vv in enumerate(dbNames):
    seasons[vv] = get_season(seasons_v[i])

df = load_sel_dust(dbDir,set(dbNames),fields,fieldType,
              nside=nside,ebvofMW_max=ebvofMW_max)
"""
df = pd.DataFrame()
for dbName in dbNames:
    df_ = load_data(dbDir, dbName, fields, fieldType=fieldType)
    df_['dbName'] = dbName
    df_['nvisits_gri'] = df_['nvisits_g']+df_['nvisits_r']+df_['nvisits_i']
    df = pd.concat((df,df_))

#load the dust_map

fDust = 'reference_files/dustmap_{}_delta_mag_dust.hdf5'.format(nside)
df_dust = pd.read_hdf(fDust)

df = df.merge(df_dust,left_on=['healpixID'],right_on=['healpixID'])

#select on dust

idx = df['ebvofMW'] < ebvofMW_max
df = df[idx]

print('nentries',len(df))
"""

if mollview_outDir != 'None':
    from sn_tools.sn_io import checkDir
    checkDir(mollview_outDir)
    
if histo_outDir != 'None':
    from sn_tools.sn_io import checkDir
    checkDir(histo_outDir)

idx = df[timescale] > 0
idx &= df[timescale] < 12
idx &= df['cadence'] > 0.

sel = df[idx]

sel = correct_year_frac(sel)

if year_frac != 1:
    sel = sel_years(sel)

selb = sel_years(sel)
hot_pixels = high_nvisits_pixels(selb,
                                 thresh_10yrs=nvisits_10yrs_max,
                                 thresh_year=nvisits_year_max)

idx = sel['healpixID'].isin(hot_pixels)

hot_spots = sel[idx]

sel = sel[~idx]

idx = sel['nvisits'] <= nvisits_year_max
   
sel = sel[idx]
print('hot spots',len(hot_spots))
#add nvisits_10 yrs
ccols = ['healpixID','dbName']
selb = sel.groupby(ccols)['nvisits'].sum().reset_index()
selb = selb.rename(columns={'nvisits':'nvisits_10yrs'})
sel = sel.merge(selb,left_on=ccols,right_on=ccols)

# select
idx = sel['nvisits_10yrs'] >= nvisits_10yrs_min
sel = sel[idx]

print(sel.columns)
bands = 'ugrizy'
vvar = ['cadence', 'nvisits', 'm5_i','nvisits_night']
for b in bands:
    vvar.append('cadence_{}'.format(b))
    vvar.append('nvisits_{}'.format(b))
    
legvar = ['cadence [night]', '$\Sigma N_{visits}$', 
          '$m_{5}^{i}$','<N$_{visits}$>/night']

for b in bands:
    legvar.append('cadence {} [night]'.format(b))
    legvar.append('$\Sigma N_{visits}^{'+b+'}$')
    
for b in ['gri']:
    vvar.append('nvisits_{}'.format(b))
    legvar.append('$\Sigma N_{visits}^{'+b+'}$')

vvar.append('ebvofMW')
legvar.append('E(B-V)')    

dict_leg = dict(zip(vvar, legvar))

if 'gen_plots' in plots:
    idx = sel['field'].isin(fields)
    sel = sel[idx]
    for vv in gen_var:
        vary = vv.split('_')[0]
        varx = vv.split('_')[1]
        if varx == timescale:
            multiplot_season(sel, varx=timescale, legx=timescale,
                             vary=vary, legy=dict_leg[vary])
        if varx == 'dist':
            multiplot_dist(sel, yvar=vary,
                           yleg=r'{}'.format(dict_leg[vary]), 
                           timescale=timescale)

if 'mollview' in plots:
    sel['year'] = sel['year'].astype(int)
    tscale = timescale
    
    if year_frac:
        tscale = 'year_frac'
    plot_mollviews(sel,dbNames,seasons,mollview_var,nvisits_10yrs_min,
                   timescale=tscale,
                   figDir=mollview_outDir,movieDir=movieDir)
    
            

if 'hist' in plots:
    plot_histos(hist_var,sel,dbNames,seasons)
    #plot_vs(sel,'nvisits','ebvofMW',seasons)
   
if 'survey_area' in plots:
    pixArea = hp.nside2pixarea(nside, degrees=True)
    plot_survey_area(sel,pixArea)

"""
print_pixel_info(sel, 109384)
print_pixel_info(sel, 109031)
"""

if show_plot:
    plt.show()
