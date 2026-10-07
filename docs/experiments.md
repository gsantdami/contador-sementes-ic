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
