import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple
import platform

# ---------------------------------------------------------
# 1. フォント設定 (Windows/Mac/Linux 対応)
# ---------------------------------------------------------
def configure_matplotlib_font():
    """
    グラフの文字を英語にするため、フォント設定は厳密でなくても大丈夫になりますが、
    念のためOS標準のフォント設定を残しておきます。
    """
    system = platform.system()
    if system == 'Darwin':  # Mac
        plt.rcParams['font.family'] = 'Hiragino Sans'
    elif system == 'Windows':  # Windows
        plt.rcParams['font.family'] = 'Arial' # 英語ならArialなどが無難
    else:
        plt.rcParams['font.family'] = 'sans-serif'

configure_matplotlib_font()

# ---------------------------------------------------------
# 2. データ処理クラス
# ---------------------------------------------------------
@dataclass
class DataFormatter:
    series_name: str  # '基本光' or 'ストークス光'
    
    def load_from_uploader(self, uploaded_file) -> pd.DataFrame:
        """Streamlitのアップロードファイルオブジェクトから読み込む"""
        uploaded_file.seek(0)
        
        header_row = None
        for i, line in enumerate(uploaded_file):
            line_str = line.decode('utf-8', errors='ignore')
            if line_str.strip().startswith('Second'):
                header_row = i
                break
        
        if header_row is None:
            st.error(f"{self.series_name}: データ内にヘッダー行('Second')が見つかりませんでした。")
            return pd.DataFrame()

        uploaded_file.seek(0)
        data = pd.read_csv(uploaded_file, header=header_row, engine='python')
        
        col_map = {}
        if 'Second' not in data.columns:
            for c in data.columns:
                if str(c).strip().lower() == 'second':
                    col_map[c] = 'Second'
                    break
        data.rename(columns=col_map, inplace=True)
        
        if 'Second' not in data.columns:
            st.error(f"{self.series_name}: 'Second' カラムが見つかりません。")
            return pd.DataFrame()
        
        second_idx = list(data.columns).index('Second')
        ch_names = []
        # Second列の後ろ4列まで取得 (CH1~CH4を想定)
        for i, name in enumerate(list(data.columns)[second_idx+1:second_idx+5], start=1):
            if name is None: break
            ch_names.append((f'CH{i}', name))
        
        if len(ch_names) < 2:
            st.error(f"{self.series_name}: CH1, CH2 のデータ列が必要です。")
            return pd.DataFrame()
        
        out = pd.DataFrame({
            'time_s': pd.to_numeric(data['Second'], errors='coerce')
        })
        for ch, src in ch_names:
            out[ch] = pd.to_numeric(data[src], errors='coerce')
        
        out = out.dropna(subset=['time_s']).reset_index(drop=True)
        out.attrs['series_name'] = self.series_name
        return out

@dataclass
class PulseAligner:
    """パルス検出と整列を行うクラス"""
    smooth_window: int = 7
    detect_method: str = 'diff'
    round_decimals: int = 9
    
    def _detect_pulse_time(self, df: pd.DataFrame, channel: str = 'CH2') -> float:
        series = df[channel].astype(float).copy()
        if self.smooth_window and self.smooth_window > 1:
            series = series.rolling(self.smooth_window, center=True, min_periods=1).mean()
        
        if self.detect_method == 'diff':
            d = np.diff(series.to_numpy(), prepend=series.iloc[0])
            idx = int(np.argmin(d))
            return float(df['time_s'].iloc[idx])
        else:
            raise ValueError(f"Unsupported method: {self.detect_method}")
    
    def align(self, basic_df: pd.DataFrame, stokes_df: pd.DataFrame
              ) -> Tuple[pd.DataFrame, Tuple[float,float]]:
        t_basic = self._detect_pulse_time(basic_df, 'CH2')
        t_stokes = self._detect_pulse_time(stokes_df, 'CH2')
        
        basic = basic_df.copy()
        stokes = stokes_df.copy()
        basic['t_aligned'] = basic['time_s'] - t_basic
        stokes['t_aligned'] = stokes['time_s'] - t_stokes
        
        basic['t_key'] = basic['t_aligned'].round(self.round_decimals)
        stokes['t_key'] = stokes['t_aligned'].round(self.round_decimals)
        
        # --- マージ対象のカラムを選定 ---
        basic_cols = ['t_key', 't_aligned', 'CH1', 'CH2']
        stokes_cols = ['t_key', 't_aligned', 'CH1', 'CH2']
        
        # ストークス光にCH3があれば、それもマージ対象に追加
        has_ch3 = 'CH3' in stokes.columns
        if has_ch3:
            stokes_cols.append('CH3')
        
        # 時間キーで内部結合（ここでCH3も時間軸が揃う）
        merged = pd.merge(basic[basic_cols],
                          stokes[stokes_cols],
                          on='t_key', how='inner', suffixes=('_basic','_stokes'))
        
        # 基本的な結合データ辞書を作成
        data_dict = {
            't_aligned_s': merged['t_key'],
            '基本光_復調(CH1)': merged['CH1_basic'],
            '基本光_透過(CH2)': merged['CH2_basic'],
            'ストークス光_復調(CH1)': merged['CH1_stokes'],
            'ストークス光_透過(CH2)': merged['CH2_stokes'],
        }
        
        # CH3が存在していた場合、'Ps'として追加
        if has_ch3:
            # suffixがついている場合とついていない場合を考慮（basicにCH3がない場合はsuffixがつかない可能性があるため）
            # ただし今回は suffixes=('_basic','_stokes') を指定しているので、
            # basicにCH3がなくても stokesにCH3があれば、基本的には 'CH3' または 'CH3_stokes' になる。
            # mergeの仕様上、片方にしかないカラムはsuffixがつかないのが一般的だが、
            # 安全のため列名を確認して取得する。
            
            if 'CH3_stokes' in merged.columns:
                data_dict['Ps'] = merged['CH3_stokes']
            elif 'CH3' in merged.columns:
                 data_dict['Ps'] = merged['CH3']
        
        aligned = pd.DataFrame(data_dict)
        
        return aligned, (t_basic, t_stokes)
    
    def create_plots(self, aligned: pd.DataFrame):
        """図を作成して返す"""
        figs = []
        
        # 1. CH1 (Demodulated Signal)
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(aligned['t_aligned_s'], aligned['基本光_復調(CH1)'], label='Fundamental (CH1)', alpha=0.8)
        ax1.plot(aligned['t_aligned_s'], aligned['ストークス光_復調(CH1)'], label='Stokes (CH1)', alpha=0.8)
        
        ax1.set_xlabel('Aligned Time [s]')
        ax1.set_ylabel('Demodulated Signal (V)')
        ax1.set_title('Demodulated Signal (Aligned)')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)
        figs.append(fig1)
        
        # 2. CH2 (Cavity Transmission)
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(aligned['t_aligned_s'], aligned['基本光_透過(CH2)'], label='Fundamental (CH2)', alpha=0.8)
        ax2.plot(aligned['t_aligned_s'], aligned['ストークス光_透過(CH2)'], label='Stokes (CH2)', alpha=0.8)
        
        ax2.set_xlabel('Aligned Time [s]')
        ax2.set_ylabel('Cavity Transmission (V)')
        ax2.set_title('Cavity Transmission (Aligned)')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)
        figs.append(fig2)
        
        return figs

# ---------------------------------------------------------
# 3. アプリケーション画面 (UI)
# ---------------------------------------------------------
def main():
    st.set_page_config(page_title="Pulse Aligner", layout="wide")
    
    st.title("📊 パルス整列ツール")
    st.markdown("""
    2つのSDS CSVファイルをアップロードして、CH2の立ち下がり（パルス）基準で時間軸を揃えます。
    ストークス光データにCH3が含まれる場合、「Ps」として出力に追加されます。
    """)
    
    # --- サイドバー設定 ---
    st.sidebar.header("設定パラメータ")
    smooth_window = st.sidebar.number_input(
        "平滑化ウィンドウ (CH2)", 
        min_value=1, value=7, step=2,
        help="パルス検出前のノイズ除去用。奇数推奨。"
    )
    round_decimals = st.sidebar.number_input(
        "時間軸のマージ精度 (桁数)", 
        min_value=1, value=9, 
        help="小数点以下の桁数で時間を丸めて結合します。"
    )

    # --- ファイルアップロード ---
    col1, col2 = st.columns(2)
    with col1:
        file_basic = st.file_uploader("📁 基本光のCSV (Series 1)", type=['csv'])
    with col2:
        file_stokes = st.file_uploader("📁 ストークス光のCSV (Series 2)", type=['csv'])

    # --- 実行処理 ---
    if file_basic is not None and file_stokes is not None:
        st.divider()
        st.subheader("解析結果")
        
        with st.spinner('データを解析中...'):
            try:
                # 読み込み
                basic_df = DataFormatter(series_name='基本光').load_from_uploader(file_basic)
                stokes_df = DataFormatter(series_name='ストークス光').load_from_uploader(file_stokes)
                
                if basic_df.empty or stokes_df.empty:
                    st.warning("データの読み込みに失敗しました。ファイルの中身を確認してください。")
                    return

                # 整列処理
                aligner = PulseAligner(
                    smooth_window=int(smooth_window),
                    round_decimals=int(round_decimals)
                )
                aligned, (t_basic, t_stokes) = aligner.align(basic_df, stokes_df)

                # ---------------------------------------------------------
                # 追加機能: 割り算とCSV出力用の整形
                # ---------------------------------------------------------
                aligned['ratio_val'] = aligned['ストークス光_復調(CH1)'] / aligned['基本光_復調(CH1)']

                # 出力用辞書の作成
                out_dict = {
                    '復調信号の基本光': aligned['基本光_復調(CH1)'],
                    '復調信号のストークス光': aligned['ストークス光_復調(CH1)'],
                    '復調信号のストークス光 ÷ 復調信号の基本光': aligned['ratio_val']
                }
                
                # Ps (ストークス光 CH3) が存在すれば追加
                if 'Ps' in aligned.columns:
                    out_dict['Ps'] = aligned['Ps']
                    st.info("ストークス光のCH3列を検出し、「Ps」として追加しました。")

                output_csv_df = pd.DataFrame(out_dict)
                # ---------------------------------------------------------

                st.success("整列および計算完了！")
                st.write(f"**検出されたパルス時間:**")
                st.write(f"- 基本光: `{t_basic:.9f} s`")
                st.write(f"- ストークス光: `{t_stokes:.9f} s`")
                
                # グラフ描画
                figs = aligner.create_plots(aligned)
                
                g_col1, g_col2 = st.columns(2)
                with g_col1:
                    st.pyplot(figs[0]) # Demodulated Signal
                with g_col2:
                    st.pyplot(figs[1]) # Cavity Transmission

                # ダウンロードボタン
                csv_data = output_csv_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                
                st.download_button(
                    label="📥 計算結果をダウンロード (CSV)",
                    data=csv_data,
                    file_name='aligned_ratio_data.csv',
                    mime='text/csv',
                    help="復調信号、比率、およびPs(存在する場合)が出力されます。"
                )
                
                with st.expander("ダウンロードされるデータの中身を確認"):
                    st.dataframe(output_csv_df)

            except Exception as e:
                st.error(f"エラーが発生しました: {e}")

    else:
        st.info("👆 上記のボタンから2つのCSVファイルをアップロードしてください。")

if __name__ == '__main__':
    main()