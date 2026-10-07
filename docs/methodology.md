# Metodologia - Seed Counter

## 1. Visão Geral

Este documento descreve a fundamentação teórica e as etapas metodológicas do projeto **Seed Counter**, cujo objetivo é a detecção e quantificação de sementes escuras dispostas sobre fundo claro (papel sulfite) a partir de técnicas clássicas de Processamento Digital de Imagens (PDI).

---

## 2. Hipóteses e Condições Iniciais

* **Iluminação e Fundo:** O fundo consiste em papel sulfite branco/claro com alta refletância.
* **Objeto de Interesse:** Sementes de coloração escura (baixo valor de intensidade).
* **Morfologia:** Formatos convexos ou quasi-elípticos, com possíveis sobreposições ou contatos pontuais.
* **Semântica:** O algoritmo independe da espécie taxonômica ou identificação biológica.

---

## 3. Pipeline de Processamento

O fluxo algorítmico é modularizado em 7 etapas fundamentadas:

```
+-----------------------------------------------------------+
| 1. Carregamento e Validação da Imagem                    |
|    (RGB/BGR, H x W x 3)                                   |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| 2. Pré-processamento                                      |
|    - Conversão para Escala de Cinza                       |
|    - Filtro Gaussiano de Suavização (Redução de Ruído)   |
|    - Normalização Opcional de Iluminação (CLAHE)          |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| 3. Segmentação por Intensidade                            |
|    - Limiarização de Otsu (THRESH_BINARY_INV)             |
|    - Comparação com Limiarização Adaptativa e Fixa        |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| 4. Limpeza Morfológica da Máscara                         |
|    - Abertura (Opening: Erosão + Dilatação)               |
|    - Fechamento (Closing: Dilatação + Erosão)             |
|    - Preenchimento de Buracos (Flood Fill)                |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| 5. Detecção e Separação de Objetos                        |
|    - Componentes Conexos / Contornos                      |
|    - Transformada de Distância Euclidiana (Distance Tr.)  |
|    - Watershed com Marcadores Topológicos                 |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| 6. Filtragem Geométrica e Contagem                        |
|    - Descarte de Ruídos por Área Mínima                   |
|    - Cálculo de Centroides, Bounding Boxes e Circularidade|
|    - Contagem Final Inteira                               |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| 7. Visualização e Diagnóstico                             |
|    - Sobreposição de Contornos e Rótulos Numéricos        |
|    - Painel Multipainel dos Passos Intermediários         |
+-----------------------------------------------------------+
```

---

## 4. Detalhamento Matemático das Etapas

### 4.1 Binarização de Otsu

O algoritmo de Otsu determina o limiar ótimo $t^*$ que minimiza a variância intra-classes $\sigma_w^2(t)$:

$$\sigma_w^2(t) = \omega_0(t)\sigma_0^2(t) + \omega_1(t)\sigma_1^2(t)$$

sendo $\omega_0$ e $\omega_1$ as probabilidades das classes de fundo e sementes. Como as sementes são escuras, a imagem binária é invertida:

$$B(x, y) = \begin{cases} 255, & \text{se } I(x, y) \le t^* \\ 0, & \text{se } I(x, y) > t^* \end{cases}$$

### 4.2 Operações Morfológicas

* **Abertura ($A \circ B = (A \ominus B) \oplus B$):** Elimina pequenos grãos ou fibras de poeira do papel menores que o elemento estruturante $B$.
* **Fechamento ($A \bullet B = (A \oplus B) \ominus B$):** Une descontinuidades e preenche cavidades reflexivas causadas pela luz ambiente sobre as sementes.

### 4.3 Separação por Transformada de Distância e Watershed

Para sementes encostadas, uma única região conectada agruparia múltiplos objetos.
1. Calcula-se a transformada de distância euclidiana da máscara $M$:
   $$D(p) = \min_{q \in M^c} \|p - q\|_2$$
2. Os centros de cada semente correspondem aos picos locais de $D(p)$, identificados por limiar relativo:
   $$\text{SureFG} = \{p \mid D(p) \ge \alpha \cdot \max(D)\}$$
3. A bacia hidrográfica (*Watershed*) inunda a partir desses marcadores, traçando as linhas de cume nas áreas de contato.
