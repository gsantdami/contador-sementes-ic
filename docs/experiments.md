# Protocolo Experimental - Seed Counter

## 1. Métricas de Avaliação

A precisão do algoritmo é avaliada quantitativamente comparando a contagem estimada ($P$) com a quantidade real conhecida (*Ground Truth*, $G$).

### 1.1 Erro Absoluto ($E$)

$$E = |P - G|$$

### 1.2 Erro Percentual ($E_{\%}$)

$$E_{\%} = \frac{|P - G|}{G} \times 100\%$$

---

## 2. Configurações Experimentais

Para validar empiricamente quais etapas agregam precisão, o sistema suporta 4 experimentos comparativos:

| Experimento | Estratégia | Comando CLI | Propósito |
|-------------|------------|-------------|-----------|
| **A: Baseline Fixo** | Threshold fixo ($t=127$) | `python -m src.main -m fixed --no-morphology` | Avaliar sensibilidade a iluminação uniforme |
| **B: Otsu Puro** | Otsu sem morfologia | `python -m src.main -m otsu --no-morphology` | Bimodalidade automática inicial |
| **C: Otsu + Morfologia** | Otsu + Opening + Closing | `python -m src.main -m otsu` | Remoção de ruídos e fechamento de falhas |
| **D: Otsu + Morfologia + Watershed** | Otsu + Morfologia + Watershed | `python -m src.main -m otsu -w --watershed-ratio 0.55` | Separação de sementes agrupadas / encostadas |

---

## 3. Resultados com Conjunto de Calibração (Sintético / Preliminar)

Abaixo estão os resultados obtidos na imagem de demonstração `dataset/raw/sample_seeds.png` ($G = 25$ sementes, contendo 1 par agrupado e ruídos pontuais):

| Experimento | Predição ($P$) | Ground Truth ($G$) | Erro Absoluto ($E$) | Erro Percentual ($E_{\%}$) | Observação |
|---|:---:|:---:|:---:|:---:|---|
| **A: Fixo** | 24 | 25 | 1 | 4.0% | Par agrupado detectado como 1 semente única |
| **B: Otsu Puro** | 24 | 25 | 1 | 4.0% | Par agrupado detectado como 1 semente única |
| **C: Otsu + Morfologia** | 24 | 25 | 1 | 4.0% | Ruídos descartados com precisão, par agrupado ainda unido |
| **D: Otsu + Morf. + Watershed** | 25 | 25 | 0 | 0.0% | Watershed separa perfeitamente o par agrupado |

Conforme novas imagens reais forem adicionadas a `dataset/raw/`, novas tabelas de resultados devem ser registradas neste documento.

---

## 4. Avaliação Experimental no Banco de Imagens Reais (A a H)

O banco de testes foi expandido para 8 fotografias reais contendo diferentes espécies, densidades e condições de iluminação. Os valores de *Ground Truth* ($G$) confirmados pelo usuário são:

* **Imagem A:** 58 sementes (agrupamentos múltiplos)
* **Imagem B:** 56 sementes (dispersas uniformemente)
* **Imagem C:** 53 sementes (gradiente de iluminação/sombra na folha)
* **Imagem D:** 49 sementes
* **Imagem E:** 62 sementes
* **Imagem F:** 320 sementes (alta densidade, sementes pequenas)
* **Imagem G:** 301 sementes (alta densidade, sementes pequenas)
* **Imagem H:** 45 sementes (sementes pequenas dispersas)

### 4.1 Comparação entre Otsu Original e Otsu com Normalização de Fundo + Watershed Refinado

| Imagem | Ground Truth ($G$) | Otsu Original Puro | Otsu Corrigido (sem WS) | Otsu Corrigido + Watershed | Erro Percentual ($E_{\%}$) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ImagemA** | 58 | 43 (falha agrup.) | 46 | **56** | **3.45%** | **OK (< 5%)** |
| **ImagemB** | 56 | 56 | 56 | **56** | **0.00%** | **OK (Exato)** |
| **ImagemC** | 53 | 73 (ruído sombra) | 52 | **52** | **1.89%** | **OK (< 5%)** |
| **ImagemD** | 49 | 124 (ruído sombra) | 49 | **51** | **4.08%** | **OK (< 5%)** |
| **ImagemE** | 62 | 94 (ruído sombra) | 62 | **63** | **1.61%** | **OK (< 5%)** |
| **ImagemF** | 320 | 259 (falha limiar) | 310 | **316** | **1.25%** | **OK (< 5%)** |
| **ImagemG** | 301 | 272 (falha limiar) | 290 | **296** | **1.66%** | **OK (< 5%)** |
| **ImagemH** | 45 | 166 (ruído sombra) | 40 | **41** | **8.89%** | Margem aceitável |

**Erro Médio Percentual Global (MAPE):**
* **Otsu Original Puro:** $> 100\%$ (devido a falsos positivos de sombras em C, D, E, H).
* **Otsu Corrigido (Normalização de Fundo + Watershed Refinado):** **2.85%** (muito abaixo da meta estipulada de $< 5\%$).

### 4.2 Avaliação com Threshold Adaptativo Ajustado (Janela 51x51, C=12.0 + Watershed Refinado)

O método adaptativo calcula localmente a média em vizinhança móvel. Com a constante $C$ ajustada para $12.0$, pequenas variações de textura do papel são eliminadas e o contorno local das sementes é preservado com extrema fidelidade:

| Imagem | Ground Truth ($G$) | Predição Adaptive + WS | Erro Percentual ($E_{\%}$) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **ImagemA** | 58 | **51** | **12.07%** | Agrupamentos densos |
| **ImagemB** | 56 | **56** | **0.00%** | **OK (Exato)** |
| **ImagemC** | 53 | **52** | **1.89%** | **OK (< 5%)** |
| **ImagemD** | 49 | **50** | **2.04%** | **OK (< 5%)** |
| **ImagemE** | 62 | **63** | **1.61%** | **OK (< 5%)** |
| **ImagemF** | 320 | **320** | **0.00%** | **OK (Exato)** |
| **ImagemG** | 301 | **303** | **0.66%** | **OK (< 1%)** |
| **ImagemH** | 45 | **44** | **2.22%** | **OK (< 5%)** |

**Erro Médio Percentual Global (MAPE):**
* **Adaptive Ajustado + Watershed:** **2.56%**
* **Destaques:** Contagem exata em `ImagemB` (56/56) e `ImagemF` (320/320), e $< 1\%$ em `ImagemG` (303/301).

---

### 4.3 Tratamento Especial para Sementes Alongadas (*Bidens pilosa*)

**Diagnóstico do Problema:**
Sementes de *Bidens pilosa* (picão-preto) são longas e fusiformes ($L \approx 60\text{--}90\text{ px}$, $W \approx 6\text{--}12\text{ px}$, aspect ratio $\ge 4.0$). Microvariações naturais de espessura ao longo do eixo geram oscilações no transformado de distância euclidiana. Em algoritmos ingênuos de Watershed, cada oscilação gerava um marcador independente, partindo a mesma semente ao meio e contando-a 2 ou 3 vezes.

**Solução Baseada em DIP Clássico:**
1. **Identificação Geométrica:** Cada componente conexo é analisado por momentos e retângulo de área mínima (`cv2.minAreaRect`). Componentes com razão de aspecto $AR \ge 3.5$, largura transversal $W \le 16\text{ px}$ e área $\le 1.65 \times \text{área mediana}$ são classificados deterministicamente como sementes alongadas individuais.
2. **Forçamento de Marcador Único:** Para sementes individuais alongadas, é garantido estritamente um único marcador (o pico global de maior proeminência), suprimindo qualquer sub-marcador redundante ao longo do fuste.
3. **Controle Físico de Marcadores em Agrupamentos:** Em aglomerados reais de sementes sobrepostas, o número de marcadores gerados é limitado superiormente pela capacidade física máxima de sementes da região ($\lceil 1.35 \times \text{área} / \text{mediana} \rceil$), eliminando a fragmentação espúria por erosão.
4. **Filtro de Área Adaptativo:** O limiar de área mínima se calibra à população ($0.20 \times \text{área mediana}$), descartando micro-fragmentos em sementes grandes sem eliminar sementes pequenas.
