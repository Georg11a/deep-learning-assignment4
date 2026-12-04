"""Local demo for the validation-selected M1 seed 23 checkpoint."""
import hashlib
import io
import json
import os
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for name,folder in [('HF_HOME','huggingface'),('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','matplotlib')]:
    os.environ.setdefault(name,str(ROOT/'cache'/folder))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from speechlab.baseline import predict_audio
from speechlab.common import EMOTIONS,digest,read_json
from speechlab.features import load_audio
from speechlab.inference import Predictor

torch.set_num_threads(4)
LABELS=dict(zip(EMOTIONS,['Anger','Disgust','Fear','Happiness','Neutral','Sadness']))
st.set_page_config(page_title='Speech Evidence Lab',page_icon='🎙️',layout='wide')
st.title('Speech Evidence Lab')
st.write('Explore speech emotion predictions, compare HW3, and test volume changes.')
st.caption('Six actor-intended labels from CREMA-D. Model probabilities do not establish a person’s actual emotional state.')
selection_path=ROOT/'runs/full/FINAL_SELECTION.json'
if not selection_path.exists():
    st.error('Restore the frozen deployment selection from the final results package.');st.stop()
selection=read_json(selection_path);checkpoint=ROOT/selection['checkpoint']
if not checkpoint.exists() or digest(checkpoint)!=selection['checkpoint_sha256']:
    st.error('The model does not match the frozen checkpoint. Restore the verified weights.');st.stop()
if checkpoint.parent.name!='M1_mean_s23':
    st.error('This demonstration requires the approved M1, seed 23 selection.');st.stop()
@st.cache_resource
def get_engine():return Predictor(checkpoint,ROOT/'cache',device='cpu')
st.sidebar.subheader('Deployed model')
st.sidebar.markdown('**M1 · seed 23**\n\nFrozen WavLM + mean pooling')
st.sidebar.caption('Selected using validation results before the final test.')
baseline_kind=st.sidebar.selectbox('Compare with HW3',['B','C'])
gain=st.sidebar.select_slider('Analysis volume (dB)',options=[-6,0,6],value=0)
st.sidebar.caption('Both models receive the same changed waveform. Playback uses the original recording.')
st.sidebar.markdown('**Try both a success and a failure.**\n\nUse “Compare volume” to inspect all three settings.')
demo_tab,results_tab,guide_tab=st.tabs(['Try audio','Results & method','Demo guide'])
with demo_tab:
    source=st.radio('Audio source',['Demo examples','Upload audio','Record microphone'],horizontal=True)
    payload=None;sample_name=None;true_label=None
    if source=='Demo examples':
        item=st.selectbox('Example',read_json(ROOT/'assets/demo/manifest.json'),format_func=lambda d:d['title'])
        path=ROOT/'assets/demo'/item['file']
        if path.exists():payload=path.read_bytes();sample_name=item['name'];true_label=item['label']
        else:st.error('The bundled example audio is missing.')
        st.caption('Curated examples show a success and confident errors; they are not a representative accuracy sample.')
    elif source=='Upload audio':
        upload=st.file_uploader('Choose a short audio clip',type=['wav','flac','ogg'])
        if upload is not None:
            if upload.size>20*1024*1024:st.error('Choose a file smaller than 20 MB.')
            else:payload=upload.getvalue();sample_name=upload.name
    else:
        recording=st.audio_input('Record a short sentence',sample_rate=16000)
        if recording is not None:payload=recording.getvalue();sample_name='Microphone recording'
        st.caption('Record in a quiet room. The model was trained on acted English recordings, which may differ from your voice.')
    if payload:
        st.audio(payload);current_key=(hashlib.sha256(payload).hexdigest(),int(gain),baseline_kind)
        if st.button('Analyze audio',type='primary'):
            try:
                start=time.perf_counter()
                with st.spinner('Loading the model and analyzing audio…'):
                    y=load_audio(io.BytesIO(payload));engine=get_engine();altered=y*10**(gain/20)
                    t=time.perf_counter();result=engine(altered);model_seconds=time.perf_counter()-t
                    base=predict_audio(altered,baseline_kind,seed=23)
                st.session_state.analysis=dict(key=current_key,y=y,result=result,base=base,seconds=time.perf_counter()-start,model_seconds=model_seconds)
                st.session_state.pop('volume_comparison',None)
            except Exception as exc:
                st.session_state.pop('analysis',None);st.error(f'Unable to analyze this input: {exc}')
        saved=st.session_state.get('analysis')
        if saved and saved['key']==current_key:
            result=saved['result'];prob=result['prob'];base=saved['base'];cols=st.columns(3)
            cols[0].metric('M1 prediction',LABELS[EMOTIONS[prob.argmax()]])
            cols[0].caption(f'Model probability: {prob.max():.2%}')
            cols[1].metric(f'HW3 {baseline_kind} · seed 23',LABELS[EMOTIONS[base.argmax()]])
            cols[1].caption(f'Model probability: {base.max():.2%}')
            cols[2].metric('Audio duration',f"{len(saved['y'])/16000:.2f} s")
            cols[2].caption(f"Analysis: {saved['seconds']:.2f} s · M1 inference: {saved['model_seconds']:.2f} s")
            if true_label:
                same=EMOTIONS[prob.argmax()]==true_label
                (st.success if same else st.warning)(f"Dataset label: {LABELS[true_label]}. The M1 prediction {'matches' if same else 'does not match'} the actor-intended label.")
            st.bar_chart(pd.DataFrame({'M1 · seed 23':prob,f'HW3 {baseline_kind} · seed 23':base},index=[LABELS[e] for e in EMOTIONS]),stack=False)
            st.subheader('What M1 uses over time')
            st.caption('M1 gives every retained frame equal pooling weight. This is a pooling diagram, not learned attention or emotion localization.')
            y=saved['y'];t=result['times'];w=result['attention'][0]
            fig,axes=plt.subplots(2,1,figsize=(10,3),sharex=True,gridspec_kw={'height_ratios':[2,1]})
            axes[0].plot(np.arange(len(y))/16000,y*10**(gain/20),color='#176B87',lw=.7)
            axes[0].set_ylabel('Amplitude');axes[0].set_title(f'Analyzed waveform ({gain:+d} dB)',loc='left',fontsize=10)
            axes[1].fill_between(t,w,color='#176B87',alpha=.3);axes[1].plot(t,w,color='#176B87',lw=1)
            axes[1].set(xlabel='Time (s)',ylabel='Pool weight',ylim=(0,float(w.max())*1.4),xlim=(0,len(y)/16000))
            for ax in axes:ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
            fig.tight_layout();st.pyplot(fig);plt.close(fig)
            if st.button('Compare volume: −6 / 0 / +6 dB'):
                with st.spinner('Re-extracting speech features at each volume…'):
                    records=[]
                    for db in [-6,0,6]:
                        altered=y*10**(db/20);p=get_engine()(altered)['prob'];b=predict_audio(altered,baseline_kind,seed=23)
                        records.append(dict(db=db,prob=p,base=b))
                    clean=next(r for r in records if r['db']==0);table=[]
                    for r in records:
                        table.append({'Gain (dB)':r['db'],'M1 prediction':LABELS[EMOTIONS[r['prob'].argmax()]],'M1 probability':float(r['prob'].max()),'Changed from 0 dB':bool(r['prob'].argmax()!=clean['prob'].argmax()),'Probability shift (TV)':float(np.abs(r['prob']-clean['prob']).sum()/2),f'HW3 {baseline_kind} prediction':LABELS[EMOTIONS[r['base'].argmax()]]})
                    st.session_state.volume_comparison=dict(key=current_key,table=table)
            comp=st.session_state.get('volume_comparison')
            if comp and comp['key']==current_key:
                st.dataframe(pd.DataFrame(comp['table']),hide_index=True,use_container_width=True)
                st.caption('Probabilities may change even when the predicted class stays the same. Features are re-extracted from scaled waveforms without clipping.')
            export=dict(model='M1_mean_s23',sample=sample_name,gain_db=gain,prediction=EMOTIONS[prob.argmax()],probabilities={e:float(p) for e,p in zip(EMOTIONS,prob)},analysis_seconds=saved['seconds'],m1_seconds=saved['model_seconds'])
            st.download_button('Download this prediction',json.dumps(export,indent=2),file_name='speech_prediction.json',mime='application/json')
        elif saved:st.info('The audio or settings changed. Select “Analyze audio” to update the result.')
    else:st.info('Choose an example, upload audio, or record a sentence to begin.')
with results_tab:
    st.subheader('Fixed deployment model · final test')
    m=read_json(ROOT/'runs/full/M1_mean_s23/eval_test/evaluation.json')['metrics'];a,b,c=st.columns(3)
    a.metric('Accuracy',f"{m['accuracy']:.2%}");b.metric('Macro-F1',f"{m['macro_f1']:.2%}");c.metric('UAR',f"{m['uar']:.2%}")
    st.caption('One fixed checkpoint: M1, seed 23 · 1,475 test recordings · 18 actors. The three-seed mean macro-F1 is 71.86%.')
    st.markdown('**Audio → frozen WavLM → saved PCA → equal frame pooling → six emotion probabilities**')
    st.write('Actor identity, sentence ID, the dataset label, and a neutral reference are not prediction inputs.')
    image_path=ROOT/'reports/test_full/report_final_test.png'
    if image_path.exists():st.image(str(image_path),caption='Validation and test. Error bars show variation across three seeds.')
    summary=pd.read_csv(ROOT/'reports/test_full/aggregate.csv')[['model','macro_f1_mean','macro_f1_sd','gain_flip_mean']].copy()
    summary.columns=['Model','Test macro-F1 (%)','Seed SD (pp)','Gain flips (%)'];summary.iloc[:,1:]=summary.iloc[:,1:]*100
    st.dataframe(summary.round(2),hide_index=True,use_container_width=True)
    st.markdown('**What the experiment supports**\n\n- SSL mean pooling improves over HW3 on this split.\n- Evidence supervision gives no consistent additional benefit.\n- RL improves hard frame selection, but remains below the soft-read model.\n- Volume changes and speaker variation remain limitations.')
    st.caption('These test speakers were examined in earlier homework; this is an exploratory comparison, not an untouched external benchmark.')
with guide_tab:
    st.subheader('A short, honest demonstration')
    st.markdown('1. Analyze the Happiness example and show six probabilities.\n2. Analyze the Disgust example and explain the confident error.\n3. Use “Compare volume” and show whether this recording changes.\n4. Upload a WAV file or record a short sentence.\n5. Open “Results & method” and distinguish the fixed checkpoint from three-seed means.')
    st.info('For M1, explain equal pooling. Slots and RL are research comparisons; the deployed model stays fixed.')
    st.caption('The first analysis may include model loading. Later timings are warm runs. Your browser controls microphone permission.')
