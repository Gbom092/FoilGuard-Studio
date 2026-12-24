# FoilGuard Studio

União do **aero_profile_tool** com o **FoilGuard** num só programa de seleção,
otimização e análise de perfis aerodinâmicos, com o XFOIL como avaliador.
Voltado a aeromodelos e a projetos SAE AeroDesign.

O núcleo (TOPSIS, otimização, robustez construtiva, missão e aeronave completa)
vem do aero_profile_tool. Do FoilGuard vieram: polares prontas na seleção,
métricas de docilidade do estol e de eficiência trimada, o método de painéis,
o túnel de vento LBM-LES (agora com malha refinada e GPU) e as calculadoras de
pré-dimensionamento. Detalhes na [seção 21](#21-módulos-herdados-do-foilguard).


## Interface gráfica (PySide6)

`python main.py` (ou `python main.py --config projeto.yaml gui`) abre a
interface nova; `python -m gui_qt projeto.yaml` também. Tema escuro e claro
(botão ☀/☾ no cabeçalho, ou Exibir › Tema escuro), barra lateral com as etapas
(Projeto completo ou Relatório de aerodinâmica) e, ao abrir, o vídeo do logo
como tela de carregamento (clique ou Esc pulam; Exibir › Mostrar a abertura e
Som da abertura desligam).

Todas as etapas estão nela: perfil 2D (seleção, otimização, sensibilidade,
editor, flape, túnel × XFOIL, escoamento 2D e LBM), CFD com o OpenFOAM,
aeronave 3D e as análises ligadas, desempenho em voo, pré-dimensionamento,
carga útil e o painel do relatório (exportação em LaTeX). Os gráficos são
gerados na hora pelas análises, nas cores do tema; na otimização e no CFD
aparecem enquanto o cálculo roda.

O projeto é o mesmo YAML e as análises salvas são o mesmo `*_analises.fgres`
da interface clássica, que continua disponível: `python main.py gui --classica`
ou Arquivo › Abrir a interface clássica. Sem o PySide6 instalado
(`pip install PySide6`), `python main.py` abre a clássica.

### Painel do projeto

A interface abre no **Painel do projeto** (Início › Painel do projeto): área,
envergadura, alongamento, massa e a margem estática pelo VLM linear, que saem
da geometria na hora, e, depois da análise completa (Polar e estabilidade),
carga útil, MTOW, corrida de decolagem contra a pista útil, velocidade de
estol, CLmax e (L/D) máxima. Cada número tem um estado (✓ ok, ⚠ atenção,
✕ problema), escrito além da cor. Embaixo ficam a checagem antes de rodar do
projeto inteiro e atalhos (Geometria, rodar a análise completa, comparar
versões, validar o solver).


O cartão **Situação do projeto** junta tudo numa tela: margem estática, trimagem,
início do estol, CLmax, decolagem, rotação, rolamento, modos, controle no estol,
longarina, servos e flutter, cada um com *passa*, *atenção*, *falha* ou *sem
cálculo* e um botão para a página que resolve. Ele só lê resultados prontos; se
a geometria mudou depois, o item pede para rodar de novo.

**Quadros.** Figuras com vários gráficos ganham abas embaixo do nome: *Todos* ou
um quadro por vez, no tamanho cheio. *Abrir em janela* abre o quadro escolhido.

### Checagem antes de rodar

Ao abrir uma página e ao clicar em rodar, o programa confere o que já dá para
saber sem calcular nada pesado e mostra um selo no topo da página (⚠ avisos,
⛔ erros; clique para ler):

- pasta de perfis vazia ou inexistente;
- aeronave instável (margem estática negativa pelo VLM linear), margem abaixo
  do mínimo ou acima do máximo (o profundor pode não rodar o avião);
- trem principal à frente do CG, ou muito atrás (rotação difícil);
- faixa de α que não deve pegar o estol (perfis e aeronave);
- Reynolds das polares longe do voo da aeronave (V·c/ν na corda média);
- pista útil zero, massa vazia zero, arquivo da hélice que não existe;
- otimização com mais de meia hora estimada.

Erros perguntam se é para rodar mesmo assim; avisos entram no topo do log.

### Comparar versões

Início › Comparar versões põe lado a lado o projeto aberto e outra versão
salva (`.yaml` ou `.fgproj`), ou duas versões salvas: só os parâmetros que
mudaram (geometria primeiro, com Δ e Δ %) e, quando as duas têm a análise
completa salva, carga útil, MTOW, decolagem, estol, CLmax, L/D e margem.

### Projeto completo (.fgproj)

Arquivo › Exportar projeto completo (`Ctrl+E`) junta tudo num arquivo só: a
configuração com a aeronave, as análises salvas, os perfis das pastas de
entrada (sem as quarentenas), o perfil ativo e os arquivos da hélice. Abrir
um `.fgproj` (Arquivo › Abrir) extrai
tudo numa pasta `<nome>_projeto` ao lado e salvar atualiza o `.fgproj` também.
Como as análises salvas são um `pickle`, ao abrir um `.fgproj` o programa
pergunta antes de carregá-las: aceite só arquivos de quem você confia.

### Validação contra ensaios

Validação › Ensaios de túnel roda o XFOIL ou o NeuralFoil no mesmo perfil e
Reynolds de ensaios publicados e mede o erro: RMS de ΔCL na faixa linear,
erro médio de CD na faixa colada, ΔCLmax (quando o ensaio passa do pico) e
RMS de ΔCm, cada um com tolerância. Vêm com o programa o Eppler 387 a
Re = 200 mil e 300 mil no túnel de baixa turbulência da NASA Langley
(McGhee, Walker e Millard, NASA TM-4062, 1988), transcritos da tabela B1 (as
linhas com dígitos ilegíveis no PDF digitalizado ficaram de fora). Para
acrescentar os seus, ponha um CSV em `inputs/validacao/`:

```
# perfil: meu_perfil.dat        (ou um NACA de 4 dígitos)
# reynolds: 300000
# fonte: túnel da equipe, 2026
alpha,cl,cd,cm
0,0.35,0.011,-0.08
...
```

Referência medida aqui: o NeuralFoil fica dentro das tolerâncias padrão nos
dois casos; o XFOIL acerta CL, CD e Cm (CD dentro de 10 %) e superestima o
CLmax em cerca de 0,1 a 0,12, o comportamento conhecido do XFOIL em perfis
finos a baixo Reynolds. O teste `tests/test_project_tools.py` acusa se o
NeuralFoil sair da tolerância.

## Instalação rápida (Windows)

```
winget install -e --id Git.Git
winget install -e --id Python.Python.3.13
```

Feche e abra o cmd, e então:

```
git clone https://github.com/Gbom092/FoilGuard-Studio.git
cd FoilGuard-Studio
py -m pip install -r requirements.txt
py main.py
```

Sem o Git, dá para baixar o código pelo botão **Code → Download ZIP** no GitHub
e descompactar.

O XFOIL não vem no repositório: baixe o `xfoil.exe` (seção 1.1, passo 6) e
coloque-o na pasta do programa. GPU NVIDIA e OpenFOAM são opcionais (seção 1.1,
passos 4, 7 e 8). As pastas de `inputs/` vêm vazias: coloque nelas os seus
arquivos `.dat` de perfis (formato Selig ou Lednicer) antes de rodar a
seleção ou a otimização.

Para atualizar para a versão mais nova:

```
cd FoilGuard-Studio
git pull
py -m pip install -r requirements.txt
```

```
ANALISAR → CLASSIFICAR → OTIMIZAR → COMPARAR → TESTAR ROBUSTEZ
```

Sete módulos que compartilham a mesma camada de análise:

| Módulo | O que responde |
|---|---|
| **1 · Seleção (TOPSIS)** | Dado um acervo de perfis, qual é o melhor para esta configuração e missão? |
| **2 · Otimização** | Quanto ainda dá para melhorar um perfil, sem estragar o resto do comportamento? |
| **3 · Sensibilidade construtiva** | Quanto do desempenho se perde quando a asa real não sai igual ao projeto? |
| **4 · Desempenho de missão** | Quanta carga o avião leva com este perfil, nesta pista? |
| **5 · Aeronave completa** | Como a asa, a empenagem e o avião inteiro se comportam (VLM)? |
| **6 · Escoamento 2D** | Onde o escoamento acelera, onde separa, como a esteira se forma? |
| **7 · Pré-dimensionamento** | Que corda, envergadura, cauda e motor enquadram o projeto em minutos? |
| **8 · CFD RANS (OpenFOAM)** | Qual a polar com transição e bolha laminar no Reynolds de projeto? |

---

## Sumário

1. [Instalação](#1-instalação) (Windows passo a passo em 1.1)
2. [Instalação do XFOIL](#2-instalação-do-xfoil)
3. [Primeiros passos](#3-primeiros-passos)
4. [Estrutura de pastas](#4-estrutura-de-pastas)
5. [Formato dos arquivos `.dat`](#5-formato-dos-arquivos-dat)
6. [Módulo 1 — Seleção por TOPSIS](#6-módulo-1--seleção-por-topsis)
7. [O método TOPSIS, passo a passo](#7-o-método-topsis-passo-a-passo)
8. [Análise de sensibilidade dos pesos](#8-análise-de-sensibilidade-dos-pesos)
9. [Módulo 2 — Otimização](#9-módulo-2--otimização)
10. [Módulo 3 — Sensibilidade construtiva](#10-módulo-3--sensibilidade-construtiva)
    - [10A. Ferramentas 2D: editor, flape, nervuras e túnel](#10a-ferramentas-2d-editor-flape-nervuras-e-túnel)
11. [Módulo 4 — Desempenho de missão](#11-módulo-4--desempenho-de-missão)
12. [Módulo 5 — Aeronave completa](#12-módulo-5--aeronave-completa)
13. [Interpretação dos resultados](#13-interpretação-dos-resultados)
14. [Configuração por arquivo](#14-configuração-por-arquivo)
15. [Missões](#15-missões)
16. [Linha de comando](#16-linha-de-comando)
17. [Desempenho, cache e paralelismo](#17-desempenho-cache-e-paralelismo)
18. [Testes](#18-testes)
19. [Solução de problemas](#19-solução-de-problemas)
20. [Decisões de projeto](#20-decisões-de-projeto)
21. [Módulos herdados do FoilGuard](#21-módulos-herdados-do-foilguard)
22. [LBM a Reynolds alto: malha refinada e GPU](#22-lbm-a-reynolds-alto-malha-refinada-e-gpu)
23. [Módulo 8 — CFD RANS com o OpenFOAM](#23-módulo-8--cfd-rans-com-o-openfoam)
24. [Estudos da aeronave 3D (interface nova)](#24-estudos-da-aeronave-3d-interface-nova)

---

## 1. Instalação

### Validação da asa 3D

Validação › Asas em túnel (3D) monta as sete asas NACA 44 da NACA TN 1270 (Neely,
Bollech, Westrick e Graham, 1947; alongamento 8 a 12, afilamento 2,5 e 3,5) e roda
a mesma análise de Polar e estabilidade no Reynolds do ensaio, contra os valores
tabelados de CLα, α de sustentação nula, CLmax, CDmin e L/D máximo. A asa é
construída por réguas: numa asa afilada a torção e a espessura não variam em linha
reta com a envergadura.

Medido aqui com o NeuralFoil: CLα −5 % em média (menos de 1 % nas asas de raiz com
até 16 % de espessura), α de sustentação nula +0,3°, CDmin −18 %, L/D máximo
+12 % e **CLmax 0,25 acima do ensaio**. O CLmax alto vem das polares 2D; use margem
sobre a V de estol calculada. O ensaio é a 3 a 4 milhões de Reynolds, acima do de
aeromodelo: confere o método 3D, não o perfil a Reynolds baixo.

### 1.1 Windows, do zero até o OpenFOAM

Todos os comandos são para o **cmd** do Windows, exceto onde indicado.

**1. Python** (o instalador já traz o Tkinter, usado pela interface):

```
winget install -e --id Python.Python.3.13
```

Feche e abra o cmd de novo e confira com `py --version`. Python 3.10 a 3.14
funcionam.

**2. Entrar na pasta do programa:**

```
cd /d "C:\Users\<usuário>\...\FoilGuard_Studio"
```

**3. Bibliotecas Python** (numpy, scipy, pandas, matplotlib, openpyxl, PyYAML,
numba, pytest):

```
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

**4. GPU NVIDIA (opcional, para o túnel LBM):**

```
py -m pip uninstall -y cupy cupy-cuda12x
py -m pip install "cupy-cuda12x[ctk]"
py diag_gpu.py
```

O `[ctk]` instala junto o compilador NVRTC que o LBM usa; não é preciso o CUDA
Toolkit à parte. Placas RTX 50 precisam de CUDA 12.8 ou mais novo. O
`diag_gpu.py` deve mostrar `Passo fundido confere: True` e o tempo por
travessia da corda na malha fina. Se aparecerem `cupy` e `cupy-cuda12x` juntos
num aviso, rode de novo as duas primeiras linhas: só um pacote do CuPy pode
estar instalado.

**5. Opcional, acelera a otimização** (pré-filtro antes do XFOIL):

```
py -m pip install neuralfoil
```

**6. XFOIL:**

```
curl -L -o XFOIL6.99.zip https://web.mit.edu/drela/Public/web/xfoil/XFOIL6.99.zip
tar -xf XFOIL6.99.zip
```

Copie o `xfoil.exe` descompactado para a pasta do programa (ou para
`C:\XFOIL`) e confira:

```
py main.py check
```

**7. WSL com Ubuntu 22.04** (para o módulo 8), no cmd **como administrador**:

```
wsl --install -d Ubuntu-22.04
```

Reinicie o PC. Na primeira abertura, o Ubuntu pede um usuário e uma senha.

**8. OpenFOAM dentro do Ubuntu**, de volta ao cmd normal:

```
wsl --set-default Ubuntu-22.04
wsl -e bash -lc "sudo apt update && sudo apt install -y openfoam"
```

Pede a senha do Ubuntu. Instala o OpenFOAM v1912, a versão testada. O
programa chama o OpenFOAM pelo WSL sozinho; não há nada a configurar no
Windows.

**9. Conferir o OpenFOAM:**

```
py main.py openfoam x.dat --re 1 --check
```

O `x.dat` não precisa existir para a verificação. Deve aparecer
`OK: OpenFOAM v1912`. Se não aparecer, veja `wsl -l -v` (o Ubuntu-22.04 deve
estar marcado com `*`) e informe o caminho do `etc/bashrc` no campo **bashrc**
de Validação › CFD (OpenFOAM).

**10. Rodar:**

```
py main.py
py -m pytest -q
```

O primeiro abre a interface; o segundo testa tudo (os testes de GPU e de
OpenFOAM são pulados se eles não estiverem instalados).

### 1.2 Linux / macOS, ou com ambiente virtual

Requer **Python 3.10 ou superior**.

```bash
git clone <repositório>   # ou descompacte o .zip
cd aero_profile_tool

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Em algumas distribuições Linux o Tkinter (usado pela interface gráfica) vem
separado:

```bash
sudo apt install python3-tk        # Debian/Ubuntu
sudo dnf install python3-tkinter   # Fedora
```

A linha de comando funciona sem Tkinter.

---

## 2. Instalação do XFOIL

O XFOIL **não** é instalado por `pip`: é um executável externo, escrito em
Fortran por Mark Drela (MIT), distribuído gratuitamente.

**Download:** <https://web.mit.edu/drela/Public/web/xfoil/>

### Windows

1. Baixe `XFOIL6.99.zip` e descompacte, por exemplo, em `C:\XFOIL`.
2. O programa procura `xfoil.exe` automaticamente no `PATH`, em `C:\XFOIL` e em
   `C:\Program Files\XFOIL`.

### Linux

```bash
sudo apt install xfoil        # se disponível na sua distribuição
# ou compile a partir do código-fonte oficial
```

### macOS

Compile o código-fonte (requer `gfortran`) ou use uma distribuição via Homebrew.

### Configurar o caminho do executável

Há quatro formas, em ordem de precedência:

1. **Interface gráfica** — menu *Ferramentas → Definir caminho do XFOIL*.
2. **Arquivo de configuração** — em `config/default_config.yaml`:

   ```yaml
   xfoil:
     executable: "C:/XFOIL/xfoil.exe"
   ```
3. **Variável de ambiente**:

   ```bash
   export XFOIL_PATH=/caminho/para/xfoil     # Linux/macOS
   set XFOIL_PATH=C:\XFOIL\xfoil.exe         # Windows
   ```
4. **`PATH` do sistema** — deixe `executable: null` e o programa encontra sozinho.

### Verificar

```bash
python main.py check
```

Saída esperada: `OK   XFOIL operacional em /caminho/para/xfoil.`

> **A janela do XFOIL nunca é aberta.** O programa envia os comandos por
> `stdin`, desativa a saída gráfica (`PLOP / G F`) e, no Windows, usa
> `CREATE_NO_WINDOW` para suprimir o console.

---

## 3. Primeiros passos

```bash
# 1. Verifique o XFOIL
python main.py check

# 2. Gere perfis NACA de exemplo nas pastas de entrada
python main.py demo

# 3. Rode a seleção
python main.py selection

# 4. Ou abra a interface gráfica
python main.py
```

Ao final, abra `outputs/reports/relatorio_selecao.html` no navegador.

Para usar os seus próprios perfis, copie os arquivos `.dat` para
`inputs/profiles_selection/` e repita o passo 3.

### Organização da interface

A navegação fica numa **barra lateral** à esquerda, na ordem em que um projeto
anda. Cada item mostra o estado: ✓ calculado nesta sessão, ⚠ desatualizado,
○ pendente, · ferramenta interativa. As ferramentas que trabalham com um
perfil só ficam agrupadas em *Ferramentas de um perfil* (recolhido).

| grupo | itens |
|---|---|
| **Início** | mapa clicável das etapas, quadro Projeto (novo, abrir, salvar, qualidade, próximo passo) e primeiros passos |
| **1 · Perfil (2D)** | Seleção (TOPSIS) · Otimização · Sensibilidade construtiva · *Ferramentas de um perfil*: Editor de perfil, Flape, Túnel × XFOIL, Escoamento 2D |
| **2 · Pré-dimensionamento** | Pré-dimensionamento |
| **3 · Aeronave (3D)** | **Geometria** · **Aerodinâmica** (Polar e estabilidade, Polar de arrasto, Estol, Hélice (esteira), Winglet / endplate) · **Estabilidade** (Estabilidade estática, Ventos laterais, Esteira × profundor, Estabilidade dinâmica) · **Controle** (Autoridade de controle, Charneira e servos) · **Desempenho** (Desempenho em voo) · **Cargas** (Peso e balanceamento, Diagrama V-n) · **Estruturas** (Estrutura) |
| **4 · Missão** | Decolagem · Carga útil |
| **5 · Validação** | CFD (OpenFOAM) |

**Fluxo do relatório de aerodinâmica.** No topo da barra lateral, *Ver:
Relatório de aerodinâmica* (ou Ferramentas › Fluxo do relatório de
aerodinâmica) troca a lista por só as etapas do relatório, na ordem de
projeto:

| etapa | itens |
|---|---|
| **1 · Perfil (2D)** | Seleção de perfis (TOPSIS) · Otimização de perfis · Sensibilidade construtiva |
| **2 · Validação 2D** | CFD 2D (OpenFOAM) |
| **3 · Aeronave (3D)** | Geometria · Polar de arrasto · Esteira da hélice · Winglet / endplate · Estol |
| **4 · Estabilidade e controle** | Downwash no profundor · Estabilidade estática · Ventos laterais · Autoridade de controle · Estabilidade dinâmica |
| **5 · Desempenho** | Decolagem · Cruzeiro e envelope |
| **6 · Fechamento** | Painel do relatório · Análise completa (tudo) |

O **Painel do relatório** lista cada etapa com o estado (✓ ⚠ ○), como ela
roda (própria aba, análise completa ou análise de voo), se está ligada
(● ligado / ○ desligado; "— ao rodar" nas que rodam pela própria aba) e os
parâmetros que determinam o resultado, lidos dos campos das abas na hora. Na
linha da análise completa aparecem as análises ligadas e as desligadas. O
painel também exporta o relatório LaTeX. A escolha do modo fica salva.

- **Topo da janela:** nome do projeto, aeronave e pasta de perfis 3D, e o
  botão **⚙ Parâmetros do projeto**, que abre numa janela à parte o XFOIL, a
  faixa de α das polares 2D e as figuras dos relatórios (valem para todas as
  abas).
- **Topo de cada aba:** título, a estimativa de tempo e os botões
  **▶ Rodar**, **■ Cancelar** e **?** (manual da aba).
- **Pasta de perfis** numa linha só (*Perfis: pasta · N perfis*), com
  *Alterar pasta…* e *Filtrar…* (o filtro só aparece quando usado). Abas que
  não leem pasta não mostram a linha.
- **Abas de um perfil só** (Editor, Flape, Túnel, Escoamento 2D, CFD) têm o
  próprio seletor e abrem com o último perfil escolhido ou gerado (vencedor da
  seleção, melhor otimizado, perfil salvo no editor), sem trocar o que já está
  carregado nelas.
- **Abas da aeronave** mostram o resumo da aeronave da Geometria.
- **Resultado primeiro:** ao terminar, o topo do lado direito mostra o estado
  ("Concluído em 3 min 12 s", falhas com atalho para o log, menu ⋯ com
  relatório, pasta e histórico), o resumo em texto, até quatro números-chave
  da aba (vencedor e nota na Seleção; CLmax, margem estática, L/D máx e carga
  útil na Polar e estabilidade; início do estol e margem do aileron no Estol;
  Vs, Vmax e RC no Desempenho…), a lista curta dos primeiros quando há ranking
  (com *Abrir no editor*, *Otimizar este*, *Copiar para perfis 3D* na linha
  escolhida; duplo clique faz a primeira) e os botões de **próximo passo**:
  *Otimizar os 3 primeiros* e *Copiar os 3 para perfis 3D* (Seleção), *Abrir
  o melhor no editor* (Otimização), *Ver o estol* e *Rodar desempenho em voo*
  (Polar e estabilidade), *Aplicar washout* sugerido (Estol), V-n, controle e
  dinâmica (Desempenho). Embaixo ficam as páginas *Detalhes* (as tabelas de
  sempre), *Gráficos* e *Log*; durante a execução aparecem o progresso e o
  log.
- **Gráficos interativos:** toda figura gravada pelo programa ganha uma cópia
  "viva" (`_interativo/<nome>.fig.pickle`, ao lado do PNG). Com *Interativo*
  marcado, a página Gráficos abre a figura de verdade, com a barra do
  matplotlib: zoom, arrasto, voltar e os valores x, y sob o cursor. Sem a
  cópia (figuras antigas), mostra o PNG.
- **Tela nítida no Windows:** o programa avisa o Windows de que lida com a
  escala de tela (125–200 %) e acerta a escala do Tk e a altura das linhas das
  tabelas; sem isso, o Windows esticava a janela e tudo ficava borrado.
- **Cores seguras para daltonismo:** estado sempre com símbolo (✓ ⚠ ✗ ● ○) e
  cores da paleta de Okabe e Ito: azul = feito, laranja = atenção, magenta
  escuro = erro (`gui/palette.py`); "ligado" continua verde, agora com ●.
- **Explicações compactas:** os parágrafos de ajuda das abas mostram só a
  primeira frase e um ⓘ; o texto inteiro aparece ao passar o mouse (e está no
  manual, F1). *Exibir › Explicações completas nas abas* volta ao texto todo.
- **Planta da Geometria:** centrada, com os comandos hachurados atrás da
  dobradiça (com o nome), CG, ponto neutro da última análise, trem principal
  (quando informado) e o disco da hélice com a esteira ligada.
- **Comparar execuções:** no Histórico, selecione duas (Ctrl + clique) e
  *Comparar*: números, o que mudou na configuração e a página **Curvas**, que
  sobrepõe as duas execuções (escolha a tabela e as colunas x e y, por exemplo
  α × CL da polar 3D). Cada execução guarda uma cópia das tabelas dela no
  histórico.
- **Gráficos na própria aba:** à direita, as páginas *Resultados*, *Gráficos*
  e *Log*. Ao terminar, a aba abre em *Gráficos (N)* com as figuras que a
  execução gravou (lista no topo, ◀ ▶ para passar, *Abrir* em tamanho real).
  As páginas Estabilidade estática, dinâmica, Autoridade de controle, Peso e
  balanceamento, V-n e Estrutura mostram os gráficos da análise de onde vêm.
- **Nada cortado em tela nenhuma:** a coluna dos parâmetros recebe a largura
  que os campos pedem (até 62 % da área). Se a tela for estreita, os textos
  longos quebram linha e os formulários em duas ou três colunas passam a uma
  coluna só, só onde for preciso; se ainda faltar espaço, aparece rolagem
  horizontal. Nas tabelas, o texto completo de uma célula aparece ao passar o
  mouse.
- *Gerar gráficos* e *Gerar relatório* ficam na caixa recolhida
  **Relatório e gráficos**, no fim de cada aba.
- **Geometria** é a única aeronave do programa: Polar e estabilidade, Estol,
  Esteira × profundor, Winglet e Missão usam todas a mesma.
- Atalhos: `Alt+0` Início, `Alt+1` … `Alt+5` primeiro item de cada grupo.

### Projeto, perfil ativo e ajuda na tela

**Projetos.** Um projeto é o próprio arquivo de configuração (YAML) com o
bloco `project` (nome, perfil ativo e de onde ele veio). *Arquivo → Novo
projeto* (`Ctrl+N`) abre um assistente de cinco perguntas: nome, missão,
faixa de Reynolds do voo (com uma calculadora `Re = V·c/ν`), pista e
rápido/equilibrado/preciso. Ele aplica a missão, põe o Reynolds do XFOIL na
média geométrica da faixa, monta as fases de voo e os pontos do multiponto
com as pontas da faixa e escolhe a qualidade. *Abrir* (`Ctrl+O`), *Salvar*
(`Ctrl+S`), *Salvar como* (`Ctrl+Shift+S`) e *Projetos recentes* ficam no
menu Arquivo. Configurações antigas abrem como projeto sem nome. A
**geometria da aeronave** vai dentro do projeto (`project.aircraft`): salvar o
projeto guarda a aeronave como ela está no editor, mesmo editada ou importada
do XFLR5 sem *Salvar aeronave*, e abrir o projeto a traz de volta. Sem esse
bloco (projetos antigos), vale o arquivo de `performance.aircraft_file`.

**As análises vão junto com o projeto.** Salvar grava, ao lado de
`projeto.yaml`, o arquivo `projeto_analises.fgres` com o último resultado de
cada aba que rodou (o mesmo que a aba mostra), a hora do cálculo, o tempo e as
figuras da galeria. Abrir o projeto põe as abas de volta como depois da
execução: tabelas, resumo, cartões, gráficos, ✓ na barra lateral e no Início
("calculado em 14/12 15:30" quando é de outro dia) e as páginas que dependem
da análise completa (estática, decolagem, ventos laterais…), sem rodar de
novo. O cabeçalho do resultado mostra "Salvo com o projeto · calculado em …".
A geometria continua vindo do projeto, nunca da análise salva. Abrir outro
projeto ou criar um novo limpa as abas. Se algum resultado não puder ser
gravado, os outros são gravados e a barra de estado diz qual ficou de fora.
As figuras ficam onde a análise as gravou (`outputs/`); se forem apagadas, a
aba volta sem os gráficos. O `.fgres` é um pickle comprimido: abra só os seus.

**Qualidade das análises** (*Arquivo → Qualidade* ou o quadro Projeto do
Início) mexe só no custo, nunca nos critérios:

| campo | Rápido | Equilibrado | Preciso |
|---|---|---|---|
| painéis do XFOIL | 160 | 220 | 300 |
| passo de α 2D [°] | 0,5 | 0,25 | 0,25 |
| população × gerações da otimização | 4 × 30 | 6 × 60 | 10 × 100 |
| realizações / lote de Monte Carlo | 5 / 15 | 10 / 30 | 20 / 60 |
| bootstrap / sorteios do ranking com incerteza | 100 / 200 | 300 / 400 | 1000 / 1000 |
| passo de α 3D [°] | 2 | 1 | 0,5 |

**Último perfil.** O projeto guarda o último perfil escolhido ou gerado
(`project.active_airfoil`): o vencedor da Seleção, o melhor perfil que
melhorou na Otimização ou o perfil salvo pelo Editor. Ele só preenche os
seletores vazios das abas de um perfil só; as análises com vários perfis usam
a pasta da própria aba. Numa otimização com vários perfis, o resumo traz uma
linha por perfil com os ganhos principais (ex.: "1º NACA4412_optimized: CLmax
+6,1 %, L/D +2,3 %").

**Modo básico e avançado.** No modo básico (padrão) as caixas de ajuste fino
ficam recolhidas, só com o título "▸ …" (um clique no título abre a caixa): método de decisão, fases/filtros/incerteza e sensibilidade dos
pesos na Seleção; algoritmo, restrições geométricas, robustez e parada na
Otimização; Monte Carlo, mapa, confiabilidade e índice na Sensibilidade; e as
caixas equivalentes no CFD, no Escoamento 2D e no Estol. Os valores delas
continuam valendo. *Exibir → Modo avançado* (`Ctrl+M`) abre todas.

**Tempo que falta.** Em cima do botão de rodar de cada página fica uma barra com a
porcentagem, o tempo decorrido e o estimado para terminar. A estimativa usa as
últimas quatro execuções daquela página neste computador, etapa por etapa, e se
ajusta ao ritmo e ao número de itens. Na primeira vez só dá para estimar a etapa
que conta itens, e a barra diz "da etapa".

**Dicas e validação na hora.** Passar o mouse sobre um campo mostra o que ele
faz, o efeito de subir ou descer e a faixa usual. Um texto que não é número, ou
um valor fora da faixa usual, ganha um ⚠ ao lado (a dica diz o motivo). Valor
fora da faixa não impede a execução; texto inválido aparece em laranja acima do
botão Executar. Os campos aceitam vírgula ou ponto decimal.

**Estimativa de custo.** Seleção, Otimização, Sensibilidade e Carga útil
mostram acima do botão Executar quantas polares e quanto tempo a execução deve
levar com os campos atuais (fases de voo, robustez, multiponto e Monte Carlo
multiplicam). Depois de cada execução a razão real/estimado é guardada por aba
e corrige as próximas estimativas naquele computador. Na otimização o número é
um teto: a busca costuma parar antes por falta de melhoria.

**Resumo, histórico e comparação.** Ao terminar, o quadro *Resumo* diz o
resultado em uma ou duas frases (vencedor, distância para o 2º, chance de ser
1º com incerteza, estabilidade quanto aos pesos, ganhos da otimização (uma
linha por perfil, na ordem do ranking, quando há vários), defeito
que mais pesa, carga útil e quem a limita), com *Abrir relatório* e *Abrir
pasta*. Cada execução bem-sucedida vai para `outputs/historico/` (resumo,
números-chave e a configuração usada). *Ferramentas → Histórico*
(`Ctrl+Shift+H`) lista as execuções, compara duas lado a lado (resultados e
o que mudou na configuração) e restaura a configuração de uma delas.

**Erros traduzidos.** As mensagens de erro dizem o que aconteceu e o que fazer
(XFOIL não convergiu, executável não encontrado, tempo esgotado, arquivo
aberto no Excel…); a mensagem técnica vem no fim e no log da aba.

**Ambiente.** Na primeira abertura, e em *Ferramentas → Verificar ambiente*,
uma tabela mostra XFOIL, pacotes Python e OpenFOAM, o que cada falta impede e
como resolver.

**Manual na tela.** O botão `?` de cada aba e `F1` abrem este manual no
navegador, já na seção da aba atual (o README é convertido para
`outputs/manual/manual.html`, sem internet).

**Atalhos.**

| tecla | ação |
|---|---|
| `Ctrl+R` ou `F5` | roda a aba atual |
| `Esc` | cancela a execução da aba atual |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` | novo / abrir / salvar projeto |
| `Ctrl+Shift+H` | histórico de execuções |
| `Ctrl+Shift+E` | relatório consolidado do projeto (LaTeX) |
| `Ctrl+M` | modo básico / avançado |
| `Ctrl+D` | modo noturno |
| `F1` | manual da aba atual |
| `Alt+0` … `Alt+5` | Início e grupos 1 a 5 |

O programa lembra o tamanho da janela, a última aba aberta, as últimas pastas
usadas, o modo básico/avançado e os projetos recentes
(`~/.foilguard_studio.json`).

**Modo noturno.** Menu *Exibir → Modo noturno* (ou `Ctrl+D`) troca a interface
inteira para cores escuras, inclusive os gráficos na tela e as janelas que
estiverem abertas. No Windows 10 (1809 ou mais novo) e 11 a barra de título e
os menus suspensos também escurecem; a barra de menus nativa, que não aceita
cores, é trocada por uma barra própria enquanto o modo noturno está ligado. A escolha fica gravada em `~/.foilguard_studio.json` e vale
na próxima vez que o programa abrir. As figuras gravadas em arquivo e as dos
relatórios continuam claras, para impressão.

---

## 4. Estrutura de pastas

```
FoilGuard_Studio/
├── main.py                   ponto de entrada (GUI e linha de comando)
├── config/
│   ├── default_config.yaml   todos os parâmetros, comentados
│   └── missions.yaml         perfis de missão prontos
├── core/                     configuração, presets, missões, logging
├── gui/                      interface Tkinter (uma aba por módulo)
├── xfoil/                    geometria, execução, parsing, polares e métricas
├── topsis/                   métricas, normalização, pesos, TOPSIS, robustez
├── optimizer/                parametrização CST, objetivos, restrições, DE/NSGA-II
├── construction/             rugosidade, abaulamento, bordo de ataque, simulador
├── iolayer/                  arquivos, exportação CSV/XLSX, relatório HTML
├── plots/                    gráficos de polares, TOPSIS, otimização e robustez
├── pipelines/                orquestração dos três fluxos
├── flow/                     painéis, túnel LBM-LES (CPU/GPU, malha refinada) e OpenFOAM
├── design/                   pré-dimensionamento rápido (calculadoras do FoilGuard)
├── tests/                    suíte de testes (pytest)
│
├── inputs/
│   ├── profiles_selection/       perfis a ranquear
│   ├── profiles_optimization/    perfis a otimizar
│   ├── profiles_sensitivity/     perfis a testar quanto à robustez
│   ├── profiles_mission/         perfis para o cálculo de carga útil
│   └── profiles_aircraft/        perfis das seções da aeronave
│                                 (vazio = usa profiles_selection)
│
└── outputs/
    ├── coefficients/         <perfil>_coef.csv com metadados
    ├── winners/              geometrias dos 5 melhores
    ├── optimized_profiles/   .dat, .csv, .json e .png de cada otimização
    ├── rankings/             ranking.csv/.xlsx, pesos, comparações
    ├── plots/                todos os gráficos
    ├── reports/              relatórios HTML
    ├── logs/                 log geral e um log por análise do XFOIL
    ├── cache/                resultados reaproveitáveis
    ├── sensitivity/          saídas do módulo 3 (estrutura própria)
    ├── mission/              saídas do módulo 4 (estrutura própria)
    └── aircraft/             saídas do módulo 5 (estrutura própria)
```

> **Nota:** o pacote de entrada/saída se chama `iolayer`, e não `io`, porque
> `io` é um módulo da biblioteca padrão do Python — um pacote local com esse
> nome quebraria importações internas do `pandas` e do `matplotlib` de forma
> difícil de diagnosticar.

---

## 5. Formato dos arquivos `.dat`

Dois formatos são aceitos e detectados automaticamente.

### Selig (o mais comum)

Nome na primeira linha; depois as coordenadas em uma sequência contínua, do
bordo de fuga pelo **extradorso** até o bordo de ataque, e de volta pelo
**intradorso** até o bordo de fuga:

```
NACA 2412
  1.000000   0.001300
  0.950000   0.011400
  ...
  0.000000   0.000000     <- bordo de ataque
  ...
  1.000000  -0.001300
```

### Lednicer

Cabeçalho com a contagem de pontos de cada superfície, depois extradorso e
intradorso, **ambos** do bordo de ataque para o bordo de fuga:

```
NACA 2412
  35.  35.

  0.000000   0.000000
  ...
```

### Validação e reparo automático

Ao carregar, cada perfil passa por:

| Verificação | Ação |
|---|---|
| Pontos NaN/infinitos | removidos |
| Pontos duplicados consecutivos | removidos |
| Escala, translação e rotação arbitrárias | normalizado para corda unitária |
| Bordo de fuga aberto | fechado preservando a linha de curvatura média |
| Menos de 20 pontos | rejeitado |
| Espessura implausível (<1 % ou >40 % da corda) | rejeitado |
| Extradorso cruzando o intradorso | rejeitado |

Perfis rejeitados são **registrados no log e no relatório**, e não interrompem
a análise dos demais. Extensões aceitas: `.dat`, `.txt`, `.csv`.

### Geometrias duplicadas

Se dois arquivos descrevem o **mesmo perfil**, ele é carregado uma única vez. A
comparação é pela forma, não pelo nome do arquivo: o mesmo perfil salvo com
nomes diferentes, em formatos diferentes (Selig e Lednicer) ou com pequenas
diferenças de arredondamento é reconhecido como duplicata.

O critério é um desvio máximo de `1e-3 c` nas distribuições de espessura e
curvatura — 0,25 mm numa corda de 250 mm, abaixo de qualquer tolerância de
fabricação, e uma ordem de grandeza menor que a diferença entre perfis
genuinamente distintos (um NACA 2412 e um 2413 diferem em `1e-2 c`).

Isso importa para a decisão: duas cópias da mesma geometria ocupariam duas
vagas do ranking e distorceriam a normalização do TOPSIS, que trata cada linha
da matriz como uma alternativa independente. O arquivo ignorado aparece na
lista de ocorrências do relatório, com o nome do perfil equivalente.

### Quarentena automática

Ao final de cada execução, os arquivos problemáticos são movidos para subpastas
**dentro da própria pasta de perfis**:

```
inputs/profiles_selection/
├── perfil_bom.dat
├── _com_erro/        geometria inválida ou perfil que não convergiu
│   ├── quebrado.dat
│   └── _motivos.txt  registro do que foi isolado, quando e por quê
└── _duplicados/      cópias de geometrias já presentes
```

Como a varredura de perfis **não é recursiva**, esses arquivos deixam
automaticamente de ser lidos nas execuções seguintes — o lote não perde mais
tempo com re-tentativas de convergência que já se sabe que vão falhar.

Nada é apagado: para reprocessar um perfil depois de ajustar painéis ou
iterações, basta arrastá-lo de volta. A separação entre as duas pastas importa
porque as causas são diferentes — uma duplicata é apenas redundante, enquanto
uma falha muitas vezes é recuperável.

A quarentena roda **depois** do relatório, então tudo o que foi isolado
continua registrado nele. Para desativar: `--no-quarantine` na linha de comando,
a caixa correspondente na GUI, ou `runtime.quarantine_failed: false` no YAML.

---

## 6. Módulo 1 — Seleção por TOPSIS

```
PERFIS → VALIDAÇÃO → XFOIL → COEFICIENTES → MÉTRICAS
      → TOPSIS → RANKING → 5 MELHORES → PASTA DE VENCEDORES
```

### Configuração aerodinâmica

A escolha da configuração define **automaticamente** as métricas e os pesos
sugeridos — sempre editáveis:

| Configuração | Prioridades sugeridas | Racional |
|---|---|---|
| **Asa** | CLref 30 % · CLmax 25 % · CL/CD 20 % · α_estol 15 % · CDref 10 % | A decolagem em pista curta escala com `W/(ρ·S·CLmax)`: sustentação vale mais que arrasto |
| **Asa voadora** | CM (piso) 30 % · CLmax 22 % · CL/CD 20 % · CLref 15 % · α_estol 13 % | Sem empenagem, o CM vira **restrição**, não critério |
| **Empenagem horizontal** | CDmin 28 % · CM≈0 25 % · CL/CD 20 % · α_estol 15 % · CDref 12 % | Opera em CL baixo: paga-se arrasto parasita, exige-se simetria |
| **Empenagem invertida** | CM alvo 35 % · CDmin 22 % · CLmin 18 % · CL/CD 15 % · α_estol 10 % | Carga negativa por projeto: o alvo de CM domina |
| **Empenagem vertical** | CDmin 35 % · CLα 25 % · CDref 20 % · α_estol 20 % | Perfil simétrico em torno de α = 0 |

### Métricas disponíveis

`CLmax` · `CLmin` · `CLref` · `CLmedio` · `CDmin` · `CDref` · `CDmax` ·
`CMref` · `CMmin` · `CMmax` · `CMmean` · `CL_CDref` · `CL_CDmax` ·
`alpha_stall` · `alpha_CLmax` · `alpha_CL_CDmax` · `alpha_zero_lift` ·
`CL_alpha` · `CD_at_CLmax` · `CL_at_CDmin` · `stall_sharpness`

### Tipos de critério

| Tipo | Significado | Exemplo |
|---|---|---|
| `benefit` | quanto maior, melhor | `CLmax` |
| `cost` | quanto menor, melhor | `CDref` |
| `target` | o mais próximo possível de um alvo | `CMref → 0` (empenagem) |
| `min_bound` | benefício **com piso obrigatório** | `CMref ≥ −0,05` (asa voadora) |
| `max_bound` | custo **com teto obrigatório** | `CDref ≤ 0,03` |

Nos dois últimos, quem viola o limite pode ser **penalizado** (score
multiplicado por `penalty_factor`) ou marcado como **inviável** (score zero),
conforme `violation_policy`. Perfis inviáveis continuam no relatório, com o
motivo da exclusão — o usuário precisa ver por que foram descartados.

### Intervalo de referência

As métricas `*ref` são calculadas num intervalo de α escolhido pelo usuário
(padrão 0° a 8°). A média é obtida por **integração trapezoidal dividida pela
largura do intervalo** — o valor médio verdadeiro, independente da densidade de
pontos, que varia quando alguns α não convergem. Também é possível usar o
máximo, o mínimo ou o valor num α específico.

### Detecção de estol

O ângulo de estol **não é assumido**: é estimado da polar por um de três
critérios configuráveis.

- **`cl_max`** — α do pico de CL, confirmado por uma queda relativa mínima
  depois do pico (evita que ruído numérico vire "estol").
- **`dcl_dalpha`** — primeiro α em que a inclinação local cai abaixo de uma
  fração da inclinação linear. Captura o joelho da curva mesmo quando o XFOIL
  não converge além do pico.
- **`hybrid`** (padrão) — o **menor** dos dois, isto é, o início do estol e não
  o seu pico. Conservador, que é o que interessa em projeto.

A curva de CL é suavizada por média móvel de fase zero antes da detecção. Se o
estol não ocorre dentro da faixa analisada, o valor é marcado como `truncated`
e deve ser lido como um **limite inferior**.

### Avaliador: XFOIL ou NeuralFoil

**Solver principal** (⚙ Parâmetros do projeto › *Solver principal das
polares 2D*, `project.solver`): XFOIL ou NeuralFoil para todas as análises
que calculam polares: aeronave 3D (polar, estol, voo, decolagem, polares com
comando defletido), missão, sensibilidade, winglet, hélice, esteira,
charneira e flape. Trocar o solver principal troca também a caixa da Seleção e
da Otimização, que continuam podendo ser escolhidas na própria aba. A
comparação com o túnel e a do relatório do CFD são sempre contra o XFOIL. O
solver aparece na barra do topo, no log ("Polares 2D pelo NeuralFoil") e nas
condições de cada seção do relatório exportado. Na sensibilidade, a transição
pela rugosidade crítica precisa da camada-limite, que só o XFOIL dá: com o
NeuralFoil ela usa a transição única.

A caixa **Avaliador aerodinâmico** (Seleção e Otimização) escolhe quem calcula
as polares:

- **XFOIL** (padrão): a referência do programa.
- **NeuralFoil**: rede neural treinada sobre milhões de execuções do XFOIL
  (`pip install neuralfoil`). Uma polar inteira sai em ~10 ms, contra segundos
  do XFOIL, e o XFOIL nem precisa estar instalado. O erro típico é de poucos %
  em CL e CD dentro da faixa de treino; perto do estol a rede tem menos certeza,
  então CLmax e α de estol são os números mais incertos. Cada polar guarda a
  `analysis_confidence` da rede (mínima e média na faixa de referência); se a
  média na faixa de referência fica abaixo de 0,5 (geometria que a rede não
  conhece), a polar vem marcada como parcial, com aviso. A transição forçada
  (rugosidade) é repassada à rede; Mach não (modelo incompressível). O tamanho
  da rede vai de `xxsmall` a `xxxlarge` (`xlarge` é o padrão).

Na **Seleção**, o NeuralFoil serve para triar centenas de perfis em segundos;
para a decisão final, rode o topo do ranking no XFOIL. Na **Otimização**, ele
vira o **avaliador único**: todos os candidatos, os casos robustos e
multiponto e as métricas do perfil final vêm da rede, sem XFOIL em nenhum
momento (o pré-filtro, que também é a rede, é desligado). Com cada avaliação
em milissegundos dá para usar população e gerações bem maiores; o ótimo
encontrado é o ótimo da rede, então confira o perfil final no XFOIL antes de
construir. O avaliador usado aparece no topo dos relatórios
("Avaliador das polares") e na estimativa de custo.

```yaml
topsis:
  evaluator: neuralfoil      # xfoil | neuralfoil
optimizer:
  evaluator: neuralfoil      # avaliador único
neuralfoil:
  model_size: xlarge
```

### Decisão: carga útil, fases de voo, filtros, Pareto e incerteza

Caixa **"Decisão: fases de voo, filtros, Pareto e incerteza"** na aba Seleção
(`topsis/extensions.py`). Tudo é opcional e desligado por padrão.

- **Carga útil (`payload_kg`)**: critério que pode ser marcado como qualquer
  outra métrica. Roda a missão (Missão › Carga útil) com a polar de cada perfil
  e devolve a carga útil em kg. Custa uma simulação de missão por perfil.
- **Fases de voo**: cada métrica vira a média ponderada das polares em vários
  Reynolds, por exemplo `decolagem 2e5 0.4; subida 3e5 0.2; cruzeiro 4e5 0.4`.
  Uma polar a mais por fase e por perfil.
- **Filtros práticos**: espessura mínima na longarina, |CMref| máximo, BF
  mínimo, sem reflex, curvatura máxima. Quem reprova sai do TOPSIS e aparece na
  aba `filtrados` do XLSX com o motivo.
- **Pareto**: marca os perfis não dominados; com `pareto_only` só eles entram
  no TOPSIS.
- **Ranking com incerteza**: Monte Carlo sobre os pesos (log-normal) e sobre as
  métricas (ruído relativo). Saem a probabilidade de cada perfil ficar em 1º, o
  rank médio e o intervalo de 90 % (aba `ranking_incerteza` e
  `outputs/plots/selection/ranking_incerteza.png`). Se dois perfis dividem a
  probabilidade de 1º lugar, a escolha entre eles não é decidida pelos números.

### Saídas

- `outputs/coefficients/<perfil>_coef.csv` — α, CL, CD, CM, CL/CD, Top_Xtr,
  Bot_Xtr, precedidos de um bloco de metadados (`# reynolds:`, `# ncrit:`,
  `# panels:`, `# alpha_min:`, `# timestamp:`, `# status:` …)
- `outputs/rankings/ranking.csv` e `.xlsx` — o XLSX traz abas extras com os
  pesos, as matrizes de auditoria e o diagnóstico de escala
- `outputs/rankings/pesos_utilizados.csv`
- `outputs/rankings/comparacao_vencedores.csv` — comparação lado a lado
- `outputs/winners/01_<perfil>.dat` … — **as geometrias originais**, copiadas
- `outputs/plots/selection/` — polares, ranking, pesos, estabilidade
- `outputs/reports/relatorio_selecao.html` — relatório autocontido

---

## 7. O método TOPSIS, passo a passo

*Technique for Order of Preference by Similarity to Ideal Solution.* Nenhuma
etapa é caixa-preta: **todas as dez** aparecem no relatório HTML e na aba
"auditoria" do XLSX.

Dada a matriz `X` (m perfis × n critérios):

**1. Matriz de decisão.** Valores brutos das métricas.

**2. Normalização.** Sem ela, `CL/CD ≈ 80` esmagaria `CD ≈ 0,02` por pura
diferença de unidade. Quatro métodos:

| Método | Fórmula | Quando usar |
|---|---|---|
| `vector` (padrão) | `r = x / ‖x‖₂` | Padrão clássico; invariante a unidade |
| `linear_max` | `r = x / max(x)` | Interpretação direta ("fração do melhor") |
| `minmax` | `r = (x − min)/(max − min)` | Escalas muito díspares; equaliza o poder de discriminação |
| `zscore` | `r = (x − μ)/σ` | Distribuições aproximadamente simétricas |

**3. Pesos.** Ver seção seguinte.

**4. Matriz ponderada.** `v = w · r`.

**5 e 6. Soluções ideal e anti-ideal.** Por critério, o melhor e o pior valor
ponderado, respeitando a direção (benefício ou custo).

**7 e 8. Distâncias.** `S⁺` e `S⁻`, de Minkowski de ordem `p` (2 = euclidiana).

**9. Coeficiente de proximidade.** `C = S⁻ / (S⁺ + S⁻) ∈ [0, 1]`.

**10. Ranking.** Ordenado por `C` decrescente, após aplicar as penalizações.

### Critérios de alvo

Uma métrica com valor desejado `x*` é convertida em desvio absoluto
`d = |x − x*|`, tratado como custo. Essa forma é preferida à `1/(|x−x*|+ε)`
citada na literatura porque preserva a escala da métrica: a forma inversa é
fortemente não linear e faz um único perfil muito próximo do alvo dominar a
coluna após a normalização. Ambas produzem a mesma **ordem**, e a forma inversa
está disponível via `target_transform="inverse"`.

### Métodos de ponderação

| Método | Como funciona | Limitação |
|---|---|---|
| `expert` (padrão) | Pesos declarados pelo usuário | Depende do conhecimento de projeto |
| `entropy` | Entropia de Shannon: critérios pouco dispersos pesam menos | Mede dispersão, não relevância física |
| `critic` | Dispersão × independência: critérios redundantes pesam menos | Idem, mas trata a correlação |
| `hybrid` | **Média geométrica** de `expert` e `critic` | Recomendado |

A média geométrica (e não a aritmética) é usada de propósito: ela impede que um
critério com peso de especialista quase nulo seja "ressuscitado" só por ter
variância alta.

Independentemente do método, um **teto anti-dominância de 45 %** por critério é
aplicado, e o excedente redistribuído proporcionalmente. Nenhum critério
sozinho decide o ranking.

### Diagnóstico de escala

O relatório traz, por critério, mínimo, máximo, média, desvio, amplitude,
coeficiente de variação e **poder discriminante**. Poder discriminante muito
baixo significa que os perfis são praticamente iguais naquele critério e ele
quase não influencia o ranking — por maior que seja o peso atribuído.

---

## 8. Análise de sensibilidade dos pesos

Um ranking só é útil para decisão se for **estável**. Se mudar um peso em 5 %
troca o vencedor, quem decidiu foi o analista, não a aerodinâmica.

### Geração das combinações

- **`grid`** (padrão) — para cada critério e cada valor entre `weight_min` e
  `weight_max`, fixa aquele peso e **renormaliza proporcionalmente** os demais,
  preservando as proporções relativas. Determinístico e interpretável.
- **`dirichlet`** — amostragem aleatória no simplex, centrada nos pesos
  nominais. Melhor cobertura quando há muitos critérios.

### Métricas produzidas

Por perfil: frequência no **Top 1**, **Top 3** e **Top 5**; posição média;
desvio da posição; melhor e pior posição; e o **Ranking Robustness Score**:

```
RRS = 0,50 · f(Top 3) + 0,25 · (qualidade da posição média)
                      + 0,25 · (constância da posição)
```

Globalmente, a **concordância média de Kendall-τ** com o ranking nominal:

| Kendall-τ | Leitura |
|---|---|
| ≥ 0,90 | ranking muito estável |
| 0,75 – 0,90 | ranking estável |
| 0,55 – 0,75 | estabilidade moderada — revise os pesos |
| < 0,55 | a escolha depende dos pesos, não dos perfis |

### Otimização automática dos pesos

Marcando *"Otimizar pesos automaticamente"*, o programa busca por **evolução
diferencial** um vetor de pesos que minimiza

```
J(w) = −E[τ(rank(w), rank(w̃))] − λ_H · H(w)/ln n + λ_P · ‖w − w⁰‖₂
```

- o primeiro termo premia **estabilidade** frente a perturbações aleatórias;
- `H(w)` é a entropia dos próprios pesos: maximizá-la **impede a concentração
  em uma única métrica**;
- o último termo ancora a solução aos pesos do especialista, evitando pesos
  estatisticamente estáveis mas aerodinamicamente sem sentido.

A evolução diferencial é usada porque o funcional é **não suave** — rankings são
funções degrau dos pesos — e portanto inacessível a métodos de gradiente. A
restrição `Σw = 1` é eliminada por parametrização *softmax*.

---

## 9. Módulo 2 — Otimização

```
PERFIS → OTIMIZAÇÃO INDIVIDUAL → XFOIL ITERATIVO → PERFIL OTIMIZADO
      → ANÁLISE FINAL → GANHOS → TOPSIS ENTRE OTIMIZADOS → RANKING FINAL
```

Um perfil por vez, com o XFOIL como avaliador.

### Parametrização geométrica

**CST** (*Class-Shape Transformation*, Kulfan 2008) — padrão:

```
y(ψ) = C(ψ)·S(ψ) + ψ·Δz_TE ,   C(ψ) = ψ^0,5 · (1−ψ)^1,0
S(ψ) = Σ Aᵢ · Bernstein(ψ)
```

Escolhida porque:

- **suavidade garantida por construção** — polinômios de Bernstein não oscilam,
  então nenhum vetor de projeto gera ondulações espúrias;
- **poucos parâmetros, muita fidelidade** — ordem 6–8 reproduz perfis de baixo
  Reynolds com erro RMS abaixo de 10⁻⁴ c;
- **coeficientes com significado físico** — `A₀` controla o raio do bordo de
  ataque (`r_LE = A₀²/2`), `Aₙ` o ângulo do bordo de fuga;
- **espaço de projeto conexo** — qualquer ponto dentro dos limites é válido,
  essencial para algoritmos populacionais.

O ajuste inicial é um problema **linear** de mínimos quadrados: exato, sem
iteração e sem mínimo local.

**Hicks-Henne** — alternativa que superpõe funções-bolha ao perfil de partida.
O vetor nulo reproduz a semente exatamente; útil para refinamento local.

### Algoritmos

| Algoritmo | Quando usar |
|---|---|
| `differential_evolution` (padrão) | Escolha geral: populacional, sem gradiente, robusto ao ruído do XFOIL, escapa de mínimos locais |
| `nsga2` | Objetivos genuinamente conflitantes e você quer ver a **fronteira de Pareto** |
| `nelder_mead` | Apenas refinamento local de uma solução já boa |

**Por que não L-BFGS-B ou SLSQP?** A função objetivo é ruidosa e localmente
descontínua — pequenas mudanças de geometria fazem pontos da polar deixarem de
convergir, criando degraus em `CLmax`. Diferenciação numérica sobre isso produz
direções de busca sem sentido.

### Objetivos disponíveis

Maximizar `CLmax`, `CLref` (num intervalo definido pelo usuário),
`alpha_stall`, `CL/CD`; minimizar `CDref`, `CDmax`, `CDmin`; aproximar `CMref`
ou `CMmin` de um alvo; ou qualquer combinação ponderada.

Cada termo é medido como **melhoria relativa ao perfil de partida**:

```
u = (f − f⁰)/|f⁰|      (maximizar)
u = (f⁰ − f)/|f⁰|      (minimizar)
u = (|f⁰−f*| − |f−f*|)/|f⁰−f*|   (alvo f*)
```

Assim `u = 0` reproduz o perfil original, `u = 0,1` é 10 % de melhoria, e os
pesos têm significado direto — comparando com justiça `CLmax ≈ 1,8`,
`CDref ≈ 0,02` e `α_estol ≈ 15°`.

### Pré-filtro por modelo substituto

A maior parte dos candidatos gerados numa busca é claramente ruim. Avaliar cada
um deles no XFOIL custa segundos, e o custo se repete centenas de vezes.

O pré-filtro usa **NeuralFoil** — uma rede neural treinada sobre milhões de
execuções do XFOIL — para estimar `CL`, `CD` e `CM` em ~3 ms e descartar os
candidatos que violam claramente as restrições, antes de chamar o solver.

Em um teste com restrição de momento apertada, **94% dos candidatos foram
descartados em 0,6 s**, evitando cerca de 25 minutos de XFOIL.

A peneira é deliberadamente **permissiva**: os limites são afrouxados em 35%
para cobrir o erro do modelo, e candidatos em que a rede reporta baixa
confiança passam direto. A razão é assimétrica — rejeitar um bom candidato
elimina permanentemente uma região do espaço de projeto, enquanto aceitar um
ruim custa apenas a execução do XFOIL que se faria de qualquer modo. O gate
rigoroso é sempre aplicado depois, sobre o resultado real.

A dependência é **opcional**:

```bash
pip install neuralfoil
```

Sem ela, o pré-filtro é ignorado e a otimização funciona normalmente, só mais
devagar. Nada quebra.

### Rampa de restrições

Restrições duras desde a primeira geração criam um problema prático: a
população inicial pode ser inteiramente inviável, e o algoritmo gasta o
orçamento procurando a região viável em vez de boas soluções dentro dela. O
caso extremo é `CM >= 0` em asa voadora, que quase nenhum perfil arbitrário
satisfaz.

Os limites começam afrouxados e apertam linearmente até o valor declarado,
completando a rampa em `constraint_ramp_fraction` do orçamento (padrão 45%):

```
progresso 0.00  ->  CMmin >= -0.050
progresso 0.50  ->  CMmin >= -0.025
progresso 1.00  ->  CMmin >=  0.000   (limite declarado)
```

O afrouxamento é **artifício de busca, não concessão no resultado**: a solução
final é sempre avaliada contra o limite original. Defina
`constraint_ramp_fraction: 0` para desativar.

### Coerência de forma com a semente

Limitar apenas o desvio máximo controla *quanto* a geometria muda, mas não
*onde* nem *de que maneira*. Duas consequências ruins: o otimizador pode
remover o reflex de um perfil de asa voadora em troca de sustentação, ou
concentrar toda a mudança no bordo de ataque.

O envelope registra da semente: espessura e curvatura em 20 estações, RMS do
arqueamento, espessura junto ao bordo de ataque e **presença de reflex**. Cada
candidato é comparado contra todos eles, com tolerâncias independentes.

O reflex é tratado como propriedade **categórica**: se a semente tem, o
candidato precisa ter. É o que impede a otimização de mudar a família do perfil.

### Bandas de busca por região

Os coeficientes de Bernstein não têm todos o mesmo efeito, e tratá-los de forma
uniforme desperdiça orçamento:

| Região | Fator | Por quê |
|---|---|---|
| Bordo de ataque | **0,55×** | Controla o raio do nariz e a bolha de separação. Variação livre gera candidatos que o XFOIL nem converge. |
| Centro | 1,00× | Banda nominal |
| Bordo de fuga | **1,60×** | Controla o reflex e o `CM`. É onde o otimizador mais precisa de liberdade, sobretudo em asa voadora. |

A transição entre as regiões é suave (interpolação em cosseno), sem
descontinuidade no espaço de projeto.

### Penalidade de dCD/dα

Arrasto médio alto e arrasto que **cresce rápido** são defeitos diferentes. O
primeiro costuma vir de atrito e espessura; o segundo indica bolha de separação
se expandindo ao longo da janela operacional — comportamento muito mais
sensível a Reynolds e a imperfeições de fabricação.

A métrica `CD_slope_ref` (inclinação de `CD(α)` no intervalo de referência) é
calculada para todo perfil e pode entrar no TOPSIS. No otimizador, valores
acima de `drag_slope_limit` são penalizados quadraticamente.

### Guarda de equilíbrio aerodinâmico

Maximizar `CLmax` sem mais nada leva naturalmente a perfis de arrasto absurdo.
Para impedir isso, métricas relevantes que **não** são objetivos declarados são
monitoradas, e qualquer degradação acima de 5 % é penalizada quadraticamente:

```
B = β · Σ [max(0, −u_k − θ)]²
```

Somado às restrições explícitas (`CM ≥ …`, `CD ≤ …`, `α_estol ≥ …`) e às
geométricas, isso mantém as soluções **aerodinamicamente equilibradas**.

### Robustez, pontos de projeto e fabricação

Caixa **"Robustez, pontos de projeto e fabricação"** na aba Otimização.

- **Otimização robusta**: cada candidato também é avaliado com defeitos de
  fabricação, transição forçada (rugosidade, `rough_xtr`) e bordo de fuga
  grosso (`te_thickness`). Modo `pior`: vale o pior caso. Modo `media`:
  `J = (1 − w)·limpo + w·média(defeitos)`. Cada caso extra é uma polar a mais
  por candidato.
- **Multiponto**: vários Reynolds com peso, por exemplo decolagem e cruzeiro.
  O objetivo é a soma ponderada dos pontos, cada um normalizado pelo perfil
  original no mesmo ponto.
- **Carga útil como objetivo**: `payload_kg` (maximizar) usa a missão.
- **Restrições de fabricação**: espessura na longarina, curvatura máxima,
  sem reflex, BF mínimo e **espessura mínima em estações** (`0,6: 6; 0,75: 4;
  0,9: 2` = x/c e espessura em % da corda; segura a parte de trás do perfil,
  que a espessura mínima global não segura). Violação vira penalidade na fase
  de geometria, antes de gastar XFOIL.
- **Bordo de fuga aberto (TGAP)**: abertura fixa do bordo de fuga [% da
  corda] aplicada ao perfil de partida, a cada candidato e ao resultado, com a
  mesma mistura do `GDES › TGAP` do XFOIL (`x·exp(−(1−x)(1/d−1))`, `d` = 0,8
  por padrão). A comparação com o original mede só a mudança de forma, e o
  teto de espessura do BF das restrições geométricas não barra a abertura
  pedida. Diferente do *BF mínimo* (filtro, não muda a forma) e do caso *BF
  grosso* da otimização robusta (teste de tolerância a defeito).

O relatório traz a tabela por caso (`caso, métrica, original, otimizado`).

### Restrições

**Geométricas:** espessura mínima e máxima, posição da espessura máxima, camber
mínimo e máximo, raio mínimo do bordo de ataque, espessura do bordo de fuga,
desvio máximo em relação ao perfil de partida, continuidade e ausência de
auto-interseção.

**Aerodinâmicas:** qualquer métrica com `>=`, `<=` ou `==` (com tolerância).

Restrições geométricas são verificadas **antes** de chamar o XFOIL — um
candidato inválido é rejeitado sem gastar a avaliação cara. O tratamento é de
**penalização exterior quadrática normalizada**, e não descarte puro: um
candidato "quase viável" ainda orienta a busca na direção certa.

### Critérios de parada

`max_iterations`, `max_time_seconds`, `tolerance` (melhoria mínima) e
`stall_generations` (gerações sem melhoria). O motivo da parada é registrado no
JSON e no relatório — se a otimização parou por orçamento e não por
convergência, ainda há ganho disponível.

### Saídas por perfil

```
outputs/optimized_profiles/
├── <perfil>_optimized.dat          geometria otimizada
├── <perfil>_optimized_coef.csv     polar do perfil otimizado
├── <perfil>_optimization.json      parâmetros, objetivos, restrições, pesos,
│                                   Re, Ncrit, iterações, valor inicial e
│                                   final, ganho percentual
└── <perfil>_optimization.png       geometria e polares, antes × depois
```

O JSON traz também o bloco `parameterization`: tipo, ordem, erro do ajuste,
vetor de partida, vetor otimizado e limites de busca de cada variável.

### Parametrização e pontos de controle

`outputs/plots/optimization/<perfil>_parametrizacao.png`, também incluída no
relatório de cada perfil:

* **CST:** em cima, a geometria (original, ajuste CST e otimizada) com um
  ponto de controle por coeficiente Aᵢ, colocado onde o termo C(ψ)·Bᵢ(ψ) é
  máximo, isto é, onde aquele coeficiente mais atua. Vazado = partida, cheio =
  otimizado, seta = deslocamento, faixa = quanto aquele coeficiente pode mover
  a superfície dentro dos limites de busca. Embaixo, para cada superfície, a
  função de forma S(ψ) = y/[√ψ(1−ψ)] e o polígono de controle de Bernstein
  (Aᵢ em ψ = i/n), que é o polígono de controle exato da curva, com os limites.
* **Hicks-Henne:** os centros das bolhas sobre a superfície, a amplitude
  otimizada de cada uma (seta, ampliada) e os limites, mais um gráfico das
  amplitudes com a forma das funções-bolha.

Em Perfil (2D) › Otimização, a subaba **Parametrização** (ao lado de *Resultados*) lista os
perfis da pasta de entrada. Clicando num deles aparece a forma do perfil com
os pontos de controle: antes de otimizar, a parametrização de partida com as
opções atuais da aba (ordem CST, amplitude); depois, a partida e o otimizado
(marcados com ✔). *Abrir completo…* mostra a figura inteira numa janela.

### Ranking final

Todos os perfis otimizados entram num TOPSIS, em um de três modos:

- **`absolute`** — qual perfil otimizado é o melhor?
- **`relative_gain`** — qual respondeu melhor à otimização? (útil para decidir
  onde investir mais esforço)
- **`hybrid`** (padrão) — combina os dois, com o ganho valendo metade do peso.

Resultado em `outputs/rankings/ranking_optimized.csv` e `.xlsx`, com valor
inicial, valor final e ganho de cada métrica.

---

## 10. Módulo 3 — Sensibilidade construtiva

```
PERFIS → GERAÇÃO DE DEFEITOS → XFOIL 2D → COMPARAÇÃO COM O IDEAL
      → VARIAÇÃO DE DESEMPENHO → ÍNDICE → RANKING DE ROBUSTEZ
```

O objetivo **não** é gerar deformações bonitas: é quantificar quanto do
desempenho se perde quando a asa real não sai igual ao projeto.

### Defeito 1 — Rugosidade de superfície

Modelada por **dois mecanismos**, porque os dois existem:

1. **Antecipação da transição laminar-turbulenta** — o efeito dominante em
   baixo Reynolds. Alguns décimos de milímetro bastam para disparar a transição
   no bordo de ataque e eliminar a extensão laminar que dá ao perfil seu baixo
   arrasto. Modelo: `xtr(k) = max(xtr_min, xtr⁰·exp(−C·k/c))`. O decaimento
   exponencial reproduz a saturação observada: depois que a transição chega ao
   bordo de ataque, mais rugosidade quase não muda nada.
2. **Perturbação geométrica** — ruído de banda limitada superposto à superfície,
   com amplitude RMS `k`, atenuado junto ao bordo de ataque e ao bordo de fuga
   para não destruir o nariz nem abrir o bordo de fuga.

O usuário define `k_min`, `k_max` e o número de níveis — distribuídos
**geometricamente**, porque o efeito satura.

> **Limitação declarada:** o XFOIL não resolve rugosidade distribuída. O modelo
> é uma **representação equivalente**, adequada para *comparar perfis entre si*,
> não para prever o CD absoluto de uma asa rugosa.

### Defeito 2 — Abaulamento entre nervuras

Onde há chapeamento — por padrão 0–15 % (bordo de ataque) e 85–100 % (bordo de
fuga) — a superfície é rígida. Entre eles, o filme fica sem apoio e abaula.

```
δ(x) = A · sin(nπ·ξ) · sin²(π·ξ),   ξ = (x − x₁)/(x₂ − x₁)
```

A janela `sin²` é o ponto importante: sem ela, a perturbação terminaria
abruptamente na fronteira do chapeamento, criando uma **descontinuidade de
inclinação** que o XFOIL leria como degrau geométrico — um pico de pressão que
seria artefato do modelo, não do defeito real.

Amplitude configurável (ex.: 0,5 %, 1 %, 2 % da corda), com um fator para cada
lado (`waviness.upper_surface_factor` e `waviness.lower_surface_factor`):
`1,0` = a superfície estufa para fora, negativo = afunda para dentro (o filme
puxado para a cavidade entre as nervuras), `0,0` = lado liso. Exemplos:
extradorso `-1` e intradorso `1` = os dois lados afundam para dentro do perfil
(filme que retrai); extradorso `1` e intradorso `0` = só o extradorso.

### Defeito 4 — Folga no bordo de fuga

Extradorso e intradorso são colados um ao outro no bordo de fuga, e o
fechamento raramente é perfeito. É um defeito **fisicamente distinto** dos
outros: rugosidade age sobre a transição, abaulamento e protuberância mudam a
curvatura local — a folga altera a **condição de Kutta**, onde a circulação em
torno do perfil é fixada. Resultado: esteira mais grossa, `CM` deslocado e
pequena perda de `dCL/dα`.

```
δ(x) = ± g · t²(3 − 2t),   t = clip((x − x₀)/L, 0, 1),   x₀ = 1 − L
```

A rampa usa *smoothstep* em vez de linear porque a derivada é nula nas duas
extremidades — uma rampa linear criaria uma quebra de inclinação que o XFOIL
leria como degrau geométrico.

### Defeito 3 — Protuberância no bordo de ataque

Gaussiana modificada, com **posição**, **amplitude** e **largura** (a meia
altura) em fração da corda, aplicável ao extradorso, ao intradorso ou a ambos,
com sinal positivo (protuberância) ou negativo (amassado):

```
δ(x) = s·A·exp(−(x−x₀)²/2σ²),   σ = w/(2√(2 ln 2))
```

A gaussiana é `C^∞`: não introduz descontinuidade de curvatura em nenhuma ordem,
evitando picos de pressão numéricos que seriam artefato do modelo.

### Defeitos 5 a 7: espessura, arqueamento e degrau/junta

Erros de molde, fresa, impressão 3D e montagem, com nível **com sinal** (para
mais e para menos do nominal):

- **Espessura máxima** (`thickness.deltas`, padrão ±0,4% c). O perfil é
  separado em linha média e semiespessura; só a semiespessura é escalada, então
  a forma da distribuição e o arqueamento ficam iguais.
- **Arqueamento máximo** (`camber.deltas`, padrão ±0,4% c). A linha média é
  escalada; num perfil simétrico, que não tem arqueamento para escalar, entra
  uma parábola `4x(1−x)·Δ` (empenamento).
- **Degrau/junta** (`step`, padrão ±0,08% c no extradorso, de 15% a 20% da
  corda). Uma faixa da superfície deslocada para fora ou para dentro, como a
  emenda do chapeamento, uma fita ou a borda de uma peça colada. As bordas são
  rampas *smoothstep* de 1% c, em vez de uma parede vertical, que o método de
  painéis não representaria.

Nos gráficos de resposta e nas tolerâncias, essas famílias aparecem dos dois
lados do zero; a tolerância sai como `−a / +b` (ou `> ±x` quando nenhum dos
lados chegou ao limite).

### Casos simulados

Perfil ideal · perfil + rugosidade (n níveis) · perfil + abaulamento (n
amplitudes × N realizações) · perfil + protuberância (n amplitudes) · perfil +
folga no bordo de fuga (n aberturas) · perfil + espessura, arqueamento e degrau
(cada nível) · perfil + **todos os defeitos combinados**.

Fora do índice, e só para os gráficos: o **lote** (com Monte Carlo ligado) e o
**mapa ao longo da corda** (seções abaixo).

### Número de bolhas: da geometria real, não de um palpite

Quantas bolhas cabem na região livre sai da **corda local** e do **espaçamento
real das nervuras**:

```
n_vãos = round( (x₂ − x₁) · c / espaçamento )
```

Uma asa de corda 750 mm com nervuras a cada 90 mm tem 6 vãos na região livre;
uma de corda 418 mm tem 3. São perturbações geometricamente distintas — bolhas
mais curtas têm curvatura local maior para a mesma amplitude.

Como `chord_mm` e `rib_spacing_mm` são grandezas que você **mede com uma
régua**, o modelo deixa de depender de um número abstrato:

```bash
python main.py sensitivity --chord-mm 750 --rib-spacing-mm 90
```

Sem esses valores, o programa usa `n_half_waves` e continua funcionando.

### Realizações de Monte Carlo

A construção real é variável: dois vãos entre nervuras nunca saem iguais.
Rodando N realizações com amplitude sorteada por vão (`bay_amplitude_cv`), o
índice deixa de ser um número e passa a ter **média e desvio**.

```bash
python main.py sensitivity --realizations 10
```

A agregação é **hierárquica**, e a ordem importa:

1. As realizações do mesmo caso são combinadas pela média — o valor esperado
   daquele defeito, dada a variabilidade de fabricação.
2. Os casos são então agregados entre si (média ou pior caso).

Agregar tudo de uma vez daria peso maior aos defeitos com mais realizações, o
que não tem significado físico. E aplicar "pior caso" diretamente sobre as
realizações escolheria o sorteio mais infeliz, não o defeito mais severo —
confundindo variabilidade com severidade.

**Para que serve na prática:** o gráfico `indice_com_incerteza.png` mostra se a
diferença entre dois perfis é maior que a variabilidade da sua própria
construção. Perfis cujas faixas se sobrepõem **não são distinguíveis** por esse
critério — escolher entre eles pela terceira casa decimal é ilusão de precisão.

O custo é direto: N realizações multiplicam por N as execuções do XFOIL dos
casos de abaulamento.

### Índice de sensibilidade

Para cada métrica, a degradação normalizada é `g = max(0, −u)`, onde `u` é a
variação relativa orientada (positivo = melhorou). Melhoras **não são
creditadas**: o objetivo é medir risco construtivo, não ganho.

```
S = Σ ωₖ · Φ(gₖ)
```

com `Φ` agregando os defeitos pela **média** (exposição típica) ou pelo **pior
caso** (projeto conservador). Os pesos `ωₖ` são configuráveis; também é possível
ver cada métrica separadamente.

A agregação é feita em níveis: realizações de Monte Carlo → caso → **família**
→ índice. Na média, cada família de defeito pesa igual, qualquer que seja o
número de níveis configurado para ela.

A variação relativa usa `|f₀|` como escala, com um piso para métricas que podem
estar perto de zero: 0,05 para os momentos (CMref, CMmin) e 0,10 para CLref e
CLmean. Sem o piso, um CM de -0,002 que vai a -0,012 viraria "-500%". O momento
entra no índice com sentido "mais negativo = pior" (mais carga de trimagem).

**Menor S = maior robustez construtiva.** A robustez é reportada como
`1/(1+S) ∈ (0, 1]`.

### Saídas

```
outputs/sensitivity/
├── profiles/       geometrias deformadas (.dat)
├── coefficients/   polares de cada caso
├── rankings/       sensitivity_ranking.csv e .xlsx
│                   (abas: mais sensíveis, detalhe por caso)
├── plots/          por perfil: mapa das imperfeições, imperfeições no perfil,
│                   estol, mapa de calor,
│                   resposta à intensidade, degradação por caso, geometrias;
│                   geral: ranking, comparação entre defeitos,
│                   desempenho × robustez
├── reports/        relatorio_sensibilidade.html
└── logs/
```

### Gráficos por perfil

* **Imperfeições no perfil** (`<perfil>_imperfeicoes.png`): o perfil com cada
  imperfeição desenhada no lugar onde fica, no nível mais forte simulado
  (deformações ampliadas, com o fator indicado; a rugosidade como faixa na
  superfície, com a transição forçada), e uma caixa por imperfeição com o que
  ela causa: ΔCLmax (absoluto e %), antecipação do estol [°], CDref,
  CL/CDref e CMref.
* **Mapa das imperfeições** (`<perfil>_mapa.png`): três painéis (CLmax ×
  CDref, CLref × CL/CDref, α_estol × CMref). Cada ponto é um caso de defeito,
  na variação em relação ao perfil sem defeito (cruz na origem). A cor é a
  família, o tamanho é a intensidade, e a linha liga os níveis da mesma
  família, do mais leve ao mais forte; o caso combinado aparece como ×.
* **Mapa de calor** (`<perfil>_mapa_calor.png`): família × métrica, com a
  variação no nível mais severo de cada defeito.
* **Resposta à intensidade** (`<perfil>_resposta.png`): variação de cada
  métrica conforme o defeito aumenta, em % da corda, com barras de dispersão
  entre realizações de Monte Carlo e uma linha na perda de referência.

* **Estol e perda de CL** (`<perfil>_estol.png`), em valores absolutos:
  curvas CL × α do perfil ideal e do nível mais forte de cada defeito (▼ início
  do estol, ▲ CLmax); mapa Δα_estol [°] × ΔCLmax com a faixa
  de tolerância; e a antecipação do estol e a perda de CLmax em função da
  intensidade de cada defeito. A tabela do relatório traz, por caso, α_estol e
  CLmax ideal e com defeito, Δα_estol [°], Δα do CLmax [°], ΔCLmax e ΔCLmax [%].

* **Monte Carlo** (`<perfil>_monte_carlo.png`, só com `monte_carlo.enabled`):
  dispersão entre realizações do defeito sorteado (a ondulação, vão a vão).
  Curvas CL × α de todas as realizações no nível mais forte, com a média, a
  faixa ±1σ e a faixa mín.–máx.; ΔCLmax, Δα estol, ΔCDref e ΔCL/CDref por
  intensidade, com cada realização, quartis e média ± 1σ; e a média acumulada
  de ΔCLmax com IC 95%, para ver se o número de realizações basta. A tabela traz
  média, σ e IC 95% da média de cada métrica e intensidade.

Todas as variações são **orientadas**: negativo = piora, também para o arrasto
(negativo = CD maior).

### Hipercubo latino e o lote fabricado

Com o Monte Carlo ligado, as realizações da ondulação usam por padrão o
**hipercubo latino** (`monte_carlo.sampling: lhs`): cada vão (e cada lado, com
`waviness.independent_surfaces`) é dividido em `n` faixas de igual
probabilidade e cada faixa recebe exatamente uma amostra. A faixa de variação é
coberta por igual com muito menos rodadas do XFOIL do que o sorteio puro
(`random`). Extradorso e intradorso agora são sorteados separadamente, como
peças entelhadas ou moldadas em duas metades.

O **lote** (`monte_carlo.lot_samples`, padrão 30) simula perfis fabricados de
verdade: cada amostra sorteia **todos os defeitos ao mesmo tempo**, por
hipercubo latino, entre 0 e o maior nível de cada família (ou entre o menor e o
maior nível, nas famílias com sinal). O lote não entra no índice; ele alimenta
a envoltória das polares e a taxa de aprovação. Custa `lot_samples` polares por
perfil. Em Perfil (2D) › Sensibilidade construtiva o campo *Amostras do lote* fica no quadro do Monte Carlo, e o
texto ao lado estima quantas polares cada perfil vai custar.

Quando uma amostra do lote (ou o caso combinado) não converge, a tabela de
casos que não convergiram e a seção do lote no relatório listam os defeitos
dela do mais extremo para o menos extremo, com a posição de cada um na faixa
sorteada (100% = o maior nível configurado). O defeito que aparece no topo de
várias amostras que falharam é o suspeito mais provável. A aba `lote` da
planilha traz também as amostras que não convergiram, com `convergiu = não`.

### Gráficos para decidir

Os gráficos respondem a três perguntas: qual o impacto no voo, onde está o
problema e qual a chance de falha. Todos ficam em
`outputs/sensitivity/plots/` e na janela *Gráficos do perfil selecionado*.

- **Envoltória das polares** (`<perfil>_envoltoria.png`). CL, CD e CL/CD × α:
  a curva nominal em preto, a faixa média ± 1σ e a faixa mín.–máx. das amostras
  (o lote, ou todos os casos de defeito quando não há lote). Cada polar é
  interpolada na grade de α do nominal só onde convergiu, e um α só tem faixa
  com pelo menos 3 amostras, porque amostras diferentes falham ou estolam em
  ângulos diferentes. Mostra se o estol antecipa e se o "balde" de baixo
  arrasto some.
- **Tornado** (`_tornado.png`). Um defeito por vez: barras com a variação de
  CLmax, CDmin e (CL/CD)max no nível mais negativo e no mais positivo de cada
  família (só o maior nas famílias sem nível negativo), da maior barra para a
  menor. Diz onde apertar o controle de qualidade.
- **Mapa ao longo da corda** (`_mapa_corda.png`, `construction.chordwise`). Um
  calombo de Hicks-Henne de 0,2% c é colocado em 12 posições entre 2% e 95% da
  corda; para cada posição a polar é recalculada. Os mapas mostram ΔCL e ΔCD
  (%) por posição e por α: as zonas críticas do perfil, em geral perto da
  transição e do pico de sucção. Custa `n_positions` polares por perfil;
  desligue em *Mapa ao longo da corda* em Perfil (2D) › Sensibilidade construtiva.
- **Erro normal ampliado** (`_erro_normal.png`). Em cima, o perfil com o
  desvio normal do caso combinado ampliado; embaixo, Δn × x/c de cada defeito
  no maior nível (contínua: extradorso; tracejada: intradorso), com o eixo em
  milímetros quando a corda real é informada. Na janela de Sensibilidade construtiva dá para
  escolher o caso (inclusive cada amostra do lote) e o fator de ampliação.
  Serve para conferir se as imperfeições geradas são coerentes com o processo
  de fabricação.
- **Aprovação do lote** (`_aprovacao.png`). Dispersão das amostras do lote em
  CDmin × CLmax e CDmin × (CL/CD)max, com histogramas nas margens, o nominal
  (estrela) e os requisitos tracejados. O título traz a **taxa de aprovação**:
  a fração do lote que atende a todos os requisitos (amostra que não convergiu
  conta como reprovada). Requisito padrão: piora de até `yield_loss_percent`
  (5%) em relação ao nominal; requisitos absolutos vão em
  `construction.requirements` (ex.: `{CLmax: 1.3, CL_CDmax: 70, CDmin: 0.010}`)
  ou nos campos da subaba *Aprovação do lote*, com *Recalcular aprovação*. A
  planilha `sensitivity_ranking.xlsx` ganha a aba `lote`, com os defeitos
  sorteados, as métricas e se cada amostra foi aprovada.

### Confiabilidade dos números

- **Rugosidade crítica.** A transição causada pela rugosidade não usa mais uma
  constante ajustada à mão. A camada limite do perfil liso é calculada pelo
  XFOIL (comando `DUMP`) no meio do intervalo de referência de α, e a
  transição acontece no primeiro ponto, a partir do bordo de ataque, em que
  `Re_k = u_k·k/ν` passa de `critical_reynolds` (padrão 600, o critério de
  rugosidade crítica de Braslow e von Doenhoff para rugosidade distribuída).
  `u_k` é a velocidade na altura da rugosidade, pelo perfil laminar de
  Pohlhausen. Como a camada limite é mais fina perto do pico de sucção, a
  rugosidade ou dispara a transição perto do bordo de ataque ou não dispara;
  quando não dispara, só a forma geométrica dela age. O relatório traz a
  transição de cada nível. O modelo antigo continua disponível
  (`roughness.transition_model: empirical`). É o critério clássico para
  rugosidade distribuída; para um resultado absoluto, compare com ensaio de
  túnel do seu perfil liso e rugoso.
- **Ruído numérico.** O perfil ideal é rodado de novo com ±30 painéis e com a
  razão de densidade BF/BA diferente. A maior variação de cada métrica só por
  isso é o ruído do XFOIL: aparece como faixa cinza no tornado e numa tabela.
  Um efeito dentro da faixa não se distingue do ruído (`noise_check`).
- **Carga útil.** Cada caso de defeito e cada amostra do lote passam pelo
  módulo 4 (aeronave e missão configuradas lá), e a carga útil máxima vira uma
  métrica como as outras: entra no tornado, nos Reynolds extras, no Sobol e na
  aprovação do lote (requisito de carga mínima) (`payload_metric`).
- **Sensibilidade global (Sobol).** Com o lote, a variação de CLmax,
  (CL/CD)max e carga útil é repartida entre os defeitos: quanto vem de cada um
  sozinho (S1) e com as interações (ST). Os índices vêm de um modelo substituto
  quadrático ajustado ao lote por regressão ridge, com a regularização escolhida
  por validação cruzada; Q² mede a qualidade dele. Abaixo de 0,5 o gráfico
  aparece hachurado e marcado "pouco confiável": aumente as amostras do lote
  (40 a 60). Transições bruscas, como a rugosidade que dispara ou não, são
  difíceis para qualquer substituto. O tornado continua: ele mostra um defeito
  por vez; o Sobol mostra o lote inteiro.
- **Distribuições medidas.** Se você medir as asas construídas, coloque média
  e desvio de cada defeito em `monte_carlo.distributions`, por exemplo
  `{waviness_amplitude: {mean: 0.006, std: 0.002}, step_height: {mean: 0, std: 0.0004}}`.
  O lote passa a sortear essas normais (pelo hipercubo latino) em vez da faixa
  uniforme.
- **Outros Reynolds.** Em `extra_reynolds` (ou no campo de Sensibilidade construtiva), cada
  Reynolds extra recalcula o perfil ideal, o maior nível de cada defeito e o
  combinado, com a transição da rugosidade recalculada também. A página
  "Outros Reynolds" mostra o efeito de cada defeito em cada Reynolds.

### Transição por faixa de α, casos refeitos e intervalos de confiança

- **Transição por faixa de α** (`roughness.alpha_bands`): com o modelo de
  Reynolds crítico, a posição de transição da rugosidade é recalculada em cada
  faixa de α a partir da camada-limite daquela faixa, e as polares são
  costuradas. Antes era uma posição única para a polar inteira.
- **Casos refeitos** (`retry_failed`): casos sem convergir são refeitos com
  passo de α pela metade, varredura nos dois sentidos e 1,5× iterações. O
  relatório lista os que foram refeitos.
- **Bootstrap** (`bootstrap`): IC 95 % do rendimento do lote (coluna
  "IC 95 %") e dos índices de Sobol (coluna "ST IC95"). Um ST cujo intervalo
  cruza o de outro parâmetro não define qual pesa mais. 0 desliga.

### Relatório em PDF

Além do `relatorio_sensibilidade.html`, a análise grava
`outputs/sensitivity/reports/relatorio_sensibilidade.pdf`, em A4, com as mesmas
seções, tabelas e figuras (tabelas largas são divididas em partes). Usa o
ReportLab, que já está no `requirements.txt`; numa instalação antiga, rode
`py -m pip install reportlab`. Sem ele, o HTML sai normalmente e o log avisa
que o PDF não foi gerado.

### Tolerâncias de fabricação

Para cada família e métrica, o relatório interpola a curva de resposta e dá a
**maior intensidade do defeito com perda menor que `tolerance_loss_percent`**
(padrão 2%), em % da corda. Por exemplo: "a ondulação pode chegar a 1,2% da
corda antes de o CLmax cair 2%". `> x` significa que nem o nível mais forte
simulado (x) chegou a essa perda. A tolerância só vale dentro da faixa
simulada; para estreitá-la, simule mais níveis.

Para o estol, a tolerância é absoluta: o maior defeito que antecipa o estol
menos de `tolerance_stall_deg` (padrão 1°) e tira menos de `tolerance_clmax`
(padrão 0,05) de CLmax.

Em Sensibilidade construtiva, o botão **Gráficos do perfil selecionado** (ou um clique duplo no
ranking) abre os gráficos e a tabela de tolerâncias numa janela
interativa, com zoom.

---

## 10A. Ferramentas 2D: editor, flape, nervuras e túnel

Abas do grupo **1 · Perfil (2D)**. O perfil de entrada pode ser um NACA de 4
dígitos, um `.dat` ou o vencedor da última seleção.

### Editor de perfil (`xfoil/shapes.py`)

Decompõe o perfil em espessura e arqueamento numa malha cosseno e recompõe
após as edições: mistura com outro perfil, espessura máxima, arqueamento
máximo, fator do raio do BA, espessura do BF e flape. Mostra a geometria e as
distribuições de espessura e arqueamento antes e depois. **Enviar para a
seleção** grava o `.dat` em `inputs/profiles_selection`.

**Nervuras em DXF** (`construction/ribs.py`): cordas em mm como lista
(`300 280 250`) ou como afilamento `raiz ponta n`. Cada nervura sai com o
contorno recuado pela espessura do revestimento, o furo da longarina (círculo
ou retângulo) em x/c e o BF cortado onde fica mais fino que o mínimo. DXF R12,
abre em qualquer CAD ou cortadora a laser. A ferramenta avisa quando a
longarina não cabe.

### Flape (`xfoil/flap_study.py`)

Gira o trecho atrás da charneira (x/c e posição vertical da charneira) para
cada deflexão e roda as polares. Saídas em `outputs/flape/<perfil>/`:

- polares por deflexão, com CLmax, αL0, cm0, L/D máx e CDmin de cada uma;
- eficácia τ = ∂α0/∂δ comparada à teoria de perfil fino,
  `τ = 1 − (θf − sen θf)/π` com `cos θf = 1 − 2·x_h` (0,61 para x_h = 0,75);
- Ch 2D da integral de Cp sobre o flape (positivo = BF para baixo), que
  alimenta a aba Charneira e servos;
- os `.dat` defletidos, se pedido.

### Túnel × XFOIL (`pipelines/airfoil_tools.py`)

Lê uma polar medida (CSV ou texto, colunas α, CL, CD, CM; cabeçalho detectado)
e compara com o XFOIL livre e com transição forçada (rugosidade). Mostra
ΔCLmax, o RMS de CL na faixa comum de α e ΔCDmin, o que indica qual das duas
hipóteses fica mais perto do ensaio. Saída em `outputs/tunel/<perfil>/tunel_xfoil.png`.

---

## 11. Módulo 4 — Desempenho de missão

### A pergunta que este módulo responde

Os três módulos anteriores respondem em escalas adimensionais: índice TOPSIS,
`CL/CD`, índice de sensibilidade. Este responde em **quilogramas** — quanta
carga o avião levanta dentro da pista disponível.

A diferença não é cosmética. A corrida de decolagem é governada pelo `CLmax`,
que fixa a velocidade de rotação, muito mais do que pela eficiência em
cruzeiro. Um perfil com `CL/CD` alto e `CLmax` modesto perde para um perfil mais
arrastado e mais sustentador. Quando o ranking em quilogramas discorda do
ranking em `CL/CD`, é o primeiro que descreve o que vai acontecer na pista.

### Cadeia de cálculo

```
POLAR 2D (XFOIL)
   ↓  perda de CLmax da asa finita (cl_3d_factor)
   ↓  arrasto induzido CL²/(π·e·AR), com efeito solo
   ↓  arrasto do resto do avião (cd0_extra)
AERONAVE
   ↓  integração da corrida: m·dV/dt = T(V) − D(V) − μ·(W − L(V))
   ↓  s = ∫ V/a dV, até V_LO = k_rot · V_estol
DISTÂNCIA DE DECOLAGEM
   ↓  razão de subida em V₂ = k_climb · V_estol, fora do efeito solo
   ↓  bisseção na massa: viável se s ≤ pista E RC ≥ RC_mín
CARGA ÚTIL MÁXIMA [kg]
```

O termo de atrito é o que torna o problema interessante: conforme a asa ganha
sustentação, o peso sobre as rodas cai e o atrito some junto. Uma asa que
sustenta cedo acelera melhor mesmo arrastando mais.

### Tração do motor

Duas fontes, nesta ordem de preferência:

**Tabela de bancada.** Um CSV com colunas `V` e `T` (aceita `velocidade`,
`speed`, `tracao`, `thrust`; vírgula ou ponto e vírgula; decimal brasileiro).
Aponte o caminho em `performance.propulsion.thrust_curve_csv` ou pela aba da
interface. Fora da faixa medida, o modelo **mantém** os valores das
extremidades em vez de extrapolar — extrapolar tração para cima é a maneira
mais fácil de o programa inventar carga que o avião não levanta.

**Modelo quadrático.** Quando só existe a tração estática:

```
T(V) = T₀ · [1 − (V / V_{T=0})²]
```

Usar tração constante seria mais simples e superestimaria a aceleração no fim
da corrida — justamente o trecho que mais pesa na distância.

### O critério de decolagem: transpor o obstáculo

A carga máxima **não** é a que rotaciona dentro da pista. É a que **alcança a
altura do obstáculo dentro da pista** — que é o critério do regulamento e é bem
mais exigente. Uma carga que levanta o nariz nos últimos metros não sobe os
90 cm seguintes, e o critério antigo a aprovaria.

O programa integra a trajetória completa no tempo:

```
rolagem     atitude fixa pelo trem de pouso, N = max(0, W − L − T·senθ)
   ↓        m·dvx/dt = T·cosθ − D − μN
rotação     a partir de V_rot a atitude sobe a taxa limitada até o máximo
   ↓
voo         γ = atan(vz/vx),  α = θ − γ
            m·dvx/dt = T·cosθ − D·cosγ − L·senγ
            m·dvz/dt = T·senθ − D·senγ + L·cosγ − W
```

O ângulo de ataque **não é imposto**: sai da diferença entre a atitude comandada
e a trajetória que o avião consegue fazer. É por isso que uma carga alta produz
o comportamento característico de levantar o nariz sem subir — a atitude cresce,
a trajetória não acompanha, e o ângulo de ataque caminha para o estol.

Configuração: `obstacle_height_m` (padrão 0,9 m; **zero recupera o critério
antigo**), `max_pitch_deg` e `pitch_rate_deg_s`.

### Propulsão eletromecânica

Além do modelo quadrático e da tabela de bancada, existe o modelo `electric`,
que resolve motor, hélice e bateria acoplados.

**Motor**, por três constantes que qualquer bancada mede:

```
I = (V − ω/Kv) / Ri        Q = (I − I0) / Kv
```

A força contraeletromotriz `ω/Kv` é o mecanismo central: quanto mais rápido o
motor gira, menos tensão sobra para empurrar corrente e menos torque ele faz.

**Hélice** de passo fixo, com `CT` e `CP` caindo com a razão de avanço
`J = V/(nD)` e se anulando perto do passo geométrico adimensional `p/D`.

**Rotação** — não é escolhida, é a raiz de `Q_motor(n) = Q_hélice(n, V)`. O
torque do motor cai com a rotação e o da hélice sobe com o quadrado dela, então
a raiz existe e é única.

**Limite de potência** do regulamento aplicado como **acelerador**: a tensão
efetiva é reduzida até que a potência de entrada iguale o limite. Isso importa —
cortar apenas a corrente, mantendo a tensão cheia no cálculo da força
contraeletromotriz, faz o equilíbrio cair numa rotação baixa demais e
**subestima a tração em mais de duas vezes**.

**Calibração pela sua bancada.** Informando `static_thrust_n`, o `CT0` é
ajustado para reproduzir a medida exatamente. Informando também `static_rpm`, o
`CP0` é calibrado por bisseção — não por fórmula fechada, porque o limitador
realimenta o problema. A forma das curvas vem da teoria; o nível vem da sua
medição.

**Bateria** com tensão caindo pelo estado de carga.

### Efeito solo pela altura instantânea

O efeito solo depende de `h/b`, e `h` muda durante a decolagem: na rolagem o
avião está a 20 cm do chão, ao transpor o obstáculo já está a 90 cm. O programa
resolve a aeronave em várias alturas (`ground_height_factors`) e interpola os
coeficientes pela **altura instantânea**, em `log h` — porque o efeito varia
rápido perto do chão e devagar longe dele.

Usar uma altura fixa erra nos dois sentidos ao mesmo tempo: superestima a
sustentação no trecho de subida, que é o que decide o obstáculo, e subestima o
ganho na rolagem.

### Por que existe o critério de subida

Sem ele, o programa aceitaria uma carga que rotaciona dentro da pista e depois
não sobe. O resultado informa **qual** dos dois critérios travou a carga:

* limitado pela **pista** → o caminho é mais `CLmax` ou menos atrito de rolagem;
* limitado pela **subida** → o problema é tração, e mexer no perfil rende pouco.

### Atmosfera

A altitude entra pela densidade, e a distância cresce aproximadamente com
`1/ρ²`. Uma competição a 600 m num dia 15 °C acima da ISA custa mais de 20 % de
pista em relação ao nível do mar em dia padrão.

### Como rodar

```bash
python main.py mission
python main.py mission --runway 60 --altitude 600 --empty-mass 3.2
python main.py mission --thrust-curve dados/bancada.csv
python main.py mission --wing-area 0.95 --span 2.4 --friction 0.08
```

Ou pela aba **4 · Desempenho (carga útil)** da interface gráfica.

Os perfis saem de `inputs/profiles_mission/`; se essa pasta estiver vazia, o
módulo usa `inputs/profiles_selection/` — normalmente são os mesmos candidatos.

### Saídas

```
outputs/mission/
├── coefficients/   polares usadas
├── rankings/       mission_payload.csv e .xlsx
│                   (aba: varredura carga × distância)
├── plots/          ranking em kg, carga × distância,
│                   carga × métrica aerodinâmica, corrida de cada perfil
└── reports/        relatorio_missao.html
```

O gráfico **carga × distância** é o mais útil para projeto: a inclinação junto
à carga máxima diz quanto o resultado perdoa erro de estimativa de peso. Curva
quase vertical significa que 200 g a mais custam a decolagem.

O gráfico **carga × CL_CDref** traz a correlação de Pearson entre as duas
escalas. Correlação alta significa que o ranking clássico já escolhia o perfil
certo; correlação baixa significa que ele respondia a outra pergunta.

### Parâmetros que mais influenciam o resultado

| Parâmetro | Efeito |
|---|---|
| `cl_3d_factor` | O mais influente: a distância escala com `1/CLmax` |
| `static_thrust_n` | Define se o limite é pista ou subida |
| `rolling_friction` | Grama alta (0,08) contra asfalto (0,03) muda muito |
| `empty_mass_kg` | Entra direto na inércia e no atrito |
| `cd0_extra` | O resto do avião costuma dominar o arrasto em baixa velocidade |

Nenhum deles é adivinhado pelo programa. São medidas de projeto, e o resultado
vale exatamente o que valem elas.

---

## 12. Módulo 5 — Aeronave completa

### O que muda em relação aos módulos anteriores

Os quatro primeiros módulos trabalham com **um perfil**. Este trabalha com a
**aeronave**: asa de várias seções, cada uma com seu perfil, mais profundor,
deriva e fuselagem. É o passo em que perguntas que não existem em 2D passam a
ter resposta — onde a asa estola, se o avião trima, qual a margem estática, e
quanto a distribuição de sustentação está custando em arrasto induzido.

### Método

**VLM (vórtices em ferradura) acoplado a faixas viscosas** — a mesma
combinação que o XFLR5 chama de VLM2.

```
GEOMETRIA (YAML ou XFLR5)
   ↓  malha de painéis: vórtice ligado a 1/4 da corda, controle a 3/4
VLM: A·Γ = −V∞·n
   ↓  sustentação por Kutta-Joukowski; arrasto induzido no plano de Trefftz
DISTRIBUIÇÃO DE CIRCULAÇÃO
   ↓  cada faixa consulta a polar XFOIL da sua seção, no seu Reynolds local
POLAR 3D + ESTOL POR SEÇÃO CRÍTICA
   ↓
TRIMAGEM, MARGEM ESTÁTICA E CARGA ÚTIL
```

O VLM sozinho não tem viscosidade: daria sustentação crescendo para sempre e
nenhum arrasto de perfil. As polares do XFOIL entram faixa a faixa, cada uma no
Reynolds da **corda local** — numa asa afilada a ponta opera com bem menos
Reynolds que a raiz, e é justamente lá que o estol costuma começar.

Os perfis são rodados em poucos níveis de Reynolds (`n_reynolds`, 3 por
padrão), distribuídos em escala logarítmica entre a menor e a maior corda, e
cada faixa interpola entre eles. Os níveis caem numa **grade fixa** (passos de
~6 %, arredondados a 1000; a ponta de baixo vai para o piso da grade e a de
cima para o teto, então a faixa real continua coberta). Assim, mexer um pouco
na corda, na velocidade ou na esteira da hélice não muda os Reynolds pedidos,
e as polares saem do cache em vez de o XFOIL rodar tudo de novo.

**Sustentação não linear** (ligada por padrão; `nonlinear_lift`, caixa
*Sustentação não linear* em Aeronave (3D) › Polar e estabilidade). Correção de ângulo de van Dam: em cada
ângulo, a torção de cada faixa é ajustada até o `cl` do VLM igualar o `cl` da
polar viscosa no ângulo efetivo da seção (`α_e = cl_VLM/2π − Δθ + α_L0`).
No trecho linear isso só ajusta a inclinação à do perfil viscoso; perto do
`clmax` a seção satura e a carga passa para as vizinhas, que é como o estol se
espalha. O estol passa a ser marcado quando o ângulo efetivo de uma faixa passa
do ângulo do `clmax` dela. Desligada, o VLM é linear como o VLM2 do XFLR5
(útil para comparar).

**Pós-estol das seções** (`post_stall`, caixa *pós-estol* ao lado). A polar do
XFOIL termina no `clmax`; além dela:

- `viterna` (padrão): extrapolação de Viterna e Corrigan até 90°, com
  `CDmax = 1,11 + 0,018·AR` pelo alongamento da asa e transição suave de 5°
  a partir do último ponto do XFOIL. O `cl` da seção cai depois do estol e o
  `cd` sobe, então a curva CL(α) 3D tem **pico** (CLmax) e queda, e o arrasto
  pós-estol entra na polar.
- `patamar`: o `cl` fica no último valor (comportamento antigo; curva só
  satura, otimista).

Com o ramo descendente o problema deixa de ter solução única (células de
estol). O acoplamento usa então um Newton por faixa e, se ele demorar, um
Levenberg–Marquardt com a Jacobiana `dcl/dθ` do VLM (uma fatoração por
iteração) e viscosidade artificial na envergadura nas faixas estoladas (Gallay
e Laurendeau, AIAA J., 2015), que escolhe a solução mais suave. Depois do pico
pode sobrar resíduo de `cl` de até ~0,05 em algumas faixas; o CL integrado é
estável, e só resíduo maior gera aviso.

**Auditoria (dez/2026).** Aferições automáticas em `tests/test_vlm_audit.py`:

| caso | antes | agora | referência |
|---|---|---|---|
| Oswald, asa retangular AR 6, 16 faixas | 1,08 | 1,01 | ≤ 1 (converge para ~0,95) |
| CLα de 2° a 12°, asa plana AR 6 | +3 % | < 1 % | constante (teoria linear) |
| CDi em solo, h/b = 0,1 / 0,2 / 0,4 | — | 0,52 / 0,71 / 0,87 | 0,51 / 0,71 / 0,88 (fórmula de Prandtl) |
| Ponto neutro da asa voadora de teste, α de 0–2° e 8–10° | andava 2 % da CMA | constante | constante (teoria linear) |

- **Arrasto induzido:** o plano de Trefftz usava uma folha de esteira linear
  por trechos que ia a zero meia faixa além da última; em malhas usuais isso
  subestimava o CDi (Oswald acima de 1). Agora são os vórtices livres de cada
  faixa, saindo do bordo de fuga, no plano perpendicular à esteira (a forma
  clássica, a do XFLR5).
- **Ramos livres das ferraduras:** saíam de 1/4 do painel já inclinados de α
  e se afastavam dos pontos de controle de trás conforme α crescia. Agora
  correm sobre a superfície até o bordo de fuga e só então seguem a esteira.
- **Limitação conhecida:** pontas quase pontudas (corda → 0) com muitas faixas
  ainda podem dar `cl` local absurdo; o programa detecta e avisa.

### Esteira da asa × profundor (`aircraft/tail_wake.py`)

O VLM resolve asa e profundor juntos, então o downwash já está na polar; esta
análise **separa** o efeito para projetar a cauda. Roda sozinha na análise
completa (seção 5.5 do relatório, abas `esteira_profundor` e
`posicao_profundor` da planilha) e pela subaba **Aeronave (3D) › Esteira ×
profundor**, que usa só o VLM linear e gera um relatório próprio em
`outputs/aircraft/esteira_profundor/` em poucos segundos.

| saída | como é calculada |
|---|---|
| ε por faixa e médio | velocidade induzida **só pela asa** (circulação da aeronave inteira) nos pontos de controle do profundor, média pela área; núcleo de meia largura de faixa para representar a folha contínua |
| dε/dα | regressão no trecho linear, comparada com `2CLα/(πA)` |
| α efetivo do profundor | `α + i_h − ε` |
| eficiência | CLα do profundor atrás da asa / isolado (potencial: `1 − dε/dα`) |
| ponto neutro perdido | `V_H · CLα_h · (dε/dα) / CLα`, em % da CMA |
| posição da esteira | centro saindo do BF da raiz com inclinação `α − ε`; meia espessura e perda de `q` pela esteira viscosa de Silverstein e Katzoff (NACA TR 648), com o `cd` viscoso da polar |
| estudo de posição | profundor deslocado de −0,5 a +1,5 CMA na vertical e braço ×0,8/1/1,2 (deriva acompanha o braço): dε/dα, eficiência, margem estática, α de equilíbrio e folga |

Avisa quando o profundor atravessa a esteira com perda de `q` acima de 5 %.
Limites: esteira reta (sem enrolamento nem afundamento), bom para ângulos
moderados; perto do estol o resultado é indicativo.

### Winglets e endplates (`aircraft/winglet.py`, `pipelines/winglet.py`)

Subaba **Aeronave (3D) › Winglet / endplate**. Gera winglets na ponta da asa como
superfícies verticais inclinadas (campo `tilt` da superfície: 0 = para cima,
\+ = topo para fora, 180 = para baixo), testa centenas de formatos e entrega o
melhor para o objetivo escolhido, com relatório, planilha e a aeronave com o
winglet em YAML (e a opção de aplicá-lo no editor).

Dois tipos, escolhidos na janela (um ou os dois): **winglet**, com inclinação
para fora livre (*cant*), e **endplate**, sempre perpendicular ao plano da asa
na ponta (`tilt = −Γ` em cima e `180° − Γ` embaixo, Γ = diedro da ponta).

| variável | faixa padrão |
|---|---|
| posição | acima, abaixo, acima e abaixo |
| altura (ao longo do winglet) | 40–200 mm |
| inferior / superior (no "acima e abaixo") | 0,3–1,0 |
| corda na base / corda da ponta da asa | 0,4–1,0 |
| afilamento (topo / base) | 0,3–1,0 |
| enflechamento do BA | 0–40° |
| inclinação para fora (*cant*) | 0–45° |
| *toe-out* | −4 a +4° |
| posição da base na corda da ponta | 0 (BA alinhados) a 1 (BF alinhados) |

Objetivos: menor **CDi** no CL de projeto, maior **CL** no α de projeto, maior
**CL/CD** no CL de projeto, maior **Cn_β**, **Cl_β** mais negativo, maior
**força lateral** (Cy_β) ou a soma ponderada dos três laterais (escalas fixas
0,05 / 0,05 / 0,2 por rad). Nos objetivos laterais a busca exige Cn_β ≥ 0 e
Cl_β ≤ 0 por padrão e limita o aumento de CD a 3 %.

- Cada formato passa pelo VLM da aeronave inteira com faixas viscosas; o
  arrasto de perfil do winglet sai da polar do XFOIL do perfil dele no
  Reynolds local (NACA de 4 dígitos é gerado se não houver `.dat`). Sem
  XFOIL, usa placa plana com transição e fator de forma.
- Comparação no **mesmo CL** e com a **área da asa** como referência.
- Restrições: envergadura total (o *cant* aumenta a envergadura; defina o
  limite do regulamento), alturas acima/abaixo da ponta (folga no solo),
  aumento de CD e de momento fletor na raiz.
- Busca: casos de referência (endplate retangular, winglet vertical,
  winglet inferior), hipercubo latino e busca por padrões nos melhores.
- Ao terminar abre uma janela com o **formato** (perspectiva, três vistas
  da ponta e cotas), **CL, CD e Cm × α** e **Cy, Cn e Cl × β** sem e com o
  winglet e a tabela do melhor de cada tipo/posição. Os mesmos gráficos vão
  para o relatório e as curvas para a planilha (abas `polar_*` e `beta_*`).
- **Levar para a geometria:** *Aplicar o melhor à geometria* (no painel do
  resultado e nos próximos passos), *Aplicar à geometria* em qualquer linha
  da lista (o melhor de cada tipo/posição) ou *Aplicar o selecionado* na
  tabela da janela de resultados. O winglet entra na **geometria atual** (as
  edições feitas depois da análise ficam) como as superfícies `winglet
  superior`/`winglet inferior`, substituindo um winglet aplicado antes; *Tirar
  o winglet da geometria* (ou a linha "sem winglet") remove. Perfil NACA de 4
  dígitos (o NACA0009 padrão) é gerado na hora pela análise completa; um
  `.dat` que só está na pasta do winglet é copiado para a pasta de perfis 3D.
  Depois rode Polar e estabilidade de novo e salve o projeto para manter.
- Aferição: endplate em asa retangular AR 6 segue Hoerner,
  e/e₀ = 1 + 1,9 h/b, dentro de 2 % (h/b = 0,05 e 0,1).

Limites: esteira reta; sem interferência viscosa na junção; a polar final
(sem e com winglet) usa a configuração completa, a busca usa o VLM linear sem
trimagem.

### Onde a asa estola — método da seção crítica

O estol começa na faixa cujo `cl` local alcança primeiro o `clmax` da própria
seção, naquele Reynolds. O resultado traz o ângulo **e a posição**:

- estol na **raiz** → o avião avisa com tremor e o aileron continua funcionando;
- estol na **ponta** → o aileron entra na região estolada e o avião rola no
  momento em que o piloto tem menos autoridade.

É a diferença entre um estol dócil e uma queda de asa, e depende da distribuição
de sustentação — que só existe em 3D. Os recursos para empurrar o estol para
dentro são o **washout** (torção negativa na ponta), o afilamento e escolher um
perfil de ponta com `clmax` maior.

### Aba 9: progressão do estol (`aircraft/stall.py`, `pipelines/stall.py`)

Subaba **Aeronave (3D) › Estol**. Usa a aeronave da subaba Geometria e as polares do XFOIL de cada seção.

1. **Método da seção crítica (linear).** O VLM linear dá `cl(y, α) = cl0(y) +
   k(y)·α`; o `clmax(y)` vem da polar da seção no Reynolds local (a velocidade
   pode ser a de estol, com fator opcional sobre o clmax 2D). A primeira faixa
   em que `cl` toca `clmax` define o **início do estol**, a posição dele e o
   **CLmax pela seção crítica**. Cada faixa tem o próprio ângulo de estol, e a
   ordem desses ângulos é a ordem em que o estol se espalha.
2. **Progressão não linear.** Depois do início, o acoplamento de van Dam deixa
   cada faixa saturar no clmax e redistribui a carga: área estolada contra α,
   mapa `cl/clmax` (y, α), CL linear e não linear e o CLmax não linear (pico,
   que aparece com o pós-estol `viterna`; com `patamar`, onde a curva achata).
   Uma faixa que estolou conta como estolada nos ângulos seguintes, mesmo que
   a solução pós-estol a "desestole".
3. **Aileron.** Os comandos antissimétricos da asa marcam o trecho do aileron;
   a aba mostra quando ele estola e quantos graus depois do início.
4. **Washout.** Torção linear de 0 até Δθ na ponta: início, CLmax e margem do
   aileron contra Δθ, com o menor washout que atinge a margem pedida.

Ao terminar abre uma janela com a **progressão interativa** (controle de α e
botão de animação: planta colorida por `cl/clmax` com as faixas estoladas
hachuradas, `cl(y)` contra `clmax(y)` e a curva CL(α)) e os gráficos da seção
crítica, ordem do estol, planta, CL e washout. Relatório em
`outputs/aircraft/estol/`.

### Voo: peso e balanceamento, desempenho, V-n, dinâmica e controle

Uma análise só (**Aeronave (3D) › Desempenho › Desempenho em voo**, ou o botão das subabas de
Aeronave 3D) que parte da polar 3D da última análise completa da mesma
geometria (roda uma se não houver) e calcula:

| subaba | o que sai | como |
|---|---|---|
| **Peso e balanceamento** | CG vazio, com 25/50/75 % da carga e carregado; margem estática em cada um; limites traseiro (margem mínima) e dianteiro (rotação); Ixx, Iyy, Izz | planilha de massas (item, massa, x, z, carga útil); inércias medidas ou pelos raios de giração de Roskam |
| **Desempenho em voo** (e Cargas › Diagrama V-n) | empuxo e potência requeridos × disponíveis; Vs, Vmin, Vmax, V(L/D)max, V de mínima potência, Vx, Vy; razão e ângulo de subida; teto de serviço e absoluto; curva (n, raio, taxa) limitada por estol, estrutura ou empuxo; pouso (aproximação, toque, corrida) | polar 3D em CL; propulsão e missão da Decolagem |
| (V-n) | Vs1, VA, VC, VD; manobra positiva e negativa; rajadas de Pratt em VC e VD; n de projeto | FAR 23.333 a 23.341 (rajadas editáveis: as de 15,24 e 7,62 m/s são de avião tripulado) |
| **Estabilidade dinâmica** | período curto, fugoide, dutch roll, espiral e rolamento: ωn, ζ, período, constante de tempo, tempo para dobrar; respostas livres | matrizes de estado de Nelson; CLα, Cmα, CLq, Cmq do VLM (q̂), Cmα̇ pela cauda com o dε/dα do VLM, derivadas laterais do módulo lateral, amortecimento da hélice dT/dV; critérios MIL-F-8785C classe I nível 1 como referência |
| **Controle** | aceleração angular de rotação em torno do trem principal (CG carregado e vazio), menor V de rotação, limite dianteiro do CG; tempo para 30° de inclinação na aproximação e no cruzeiro; leme no vento de través e vento máximo; deflexão de trimagem do profundor no envelope | VLM em efeito solo com o profundor no curso máximo; momentos de sustentação, arrasto, peso e tração no trem |

A matriz longitudinal foi conferida com o exemplo do Navion de Nelson
(período curto ωn = 3,6 rad/s, ζ = 0,69; fugoide ωn = 0,214 rad/s, ζ = 0,08).

### Polar de arrasto e arrasto parasita por componente (`aircraft/drag_polar.py`, `aircraft/drag_buildup.py`)

Subaba **Aeronave (3D) › Polar de arrasto**. Parte da polar 3D da última
análise completa (roda uma se a geometria mudou) e separa o arrasto em
induzido (VLM), de perfil (XFOIL, faixa a faixa, asa e empenagens) e parasita.

O parasita sai de um **build-up** por componente, em área de arrasto
`CD·A` referida à área alar:

| componente | modelo |
|---|---|
| fuselagem (da Geometria) | `Cf·FF·Q·Swet`; Cf misto laminar (Blasius) + turbulento (Schlichting) com a fração laminar informada e o Reynolds de corte da rugosidade; `FF = 1 + 60/f³ + f/400` (Raymer) |
| carenagem (corpo alinhado) | idem, com o comprimento e o diâmetro da peça |
| roda, perna de trem, cilindro, placa | CD frontal típico de Hoerner (0,25; 1,2; 1,1; 1,17) ou o informado |
| livre | `CD·A` direto (motor, spinner, câmera…) |
| interferência, protuberâncias | % sobre a soma |

Saem o ajuste `CD = CD0 + k·CL²` (e o Oswald da aeronave completa), o
ajuste deslocado `CDmin + k'(CL − CLminD)²`, (L/D) máx, `CL^1,5/CD` máx, as
velocidades de mínimo arrasto e mínima potência, a composição do arrasto e as
curvas de arrasto e potência contra V (com o CD0 parasita recalculado em cada
velocidade) junto com a tração disponível. Marcando *Usar o build-up na polar
3D*, o parasita do build-up substitui o da fuselagem (`skin_friction` +
`extra_cd0`) em Polar e estabilidade, Estol, winglet e decolagem
(`performance.drag`).

Desmarcando **Incluir o arrasto parasita da fuselagem** (na mesma caixa ou
no quadro *Calculado junto com esta análise*), a polar 3D sai sem o CD0 da
fuselagem: sem build-up, o parasita é zero (inclusive o `extra_cd0`), e o
arrasto é só induzido + perfil da asa e da empenagem; com build-up, entram só
os componentes da lista. Vale para Polar e estabilidade, Estol, winglet,
hélice e a otimização da configuração (`performance.drag.include_fuselage`).

### Esteira da hélice (`aircraft/slipstream.py`, `aircraft/slipstream_study.py`)

Subaba **Aeronave (3D) › Hélice (esteira)**. Disco atuador pela quantidade de
movimento: `v_i = ½(−V + √(V² + 2T/ρA))` no disco, `Δu(x) = v_i(1 + x/√(x²+R²))`
atrás dele (2 v_i longe), contração por continuidade e rotação (swirl) pelo
torque `Q = T(V+v_i)/(0,85 Ω)`, com núcleo de Scully no cubo e metade do swirl
recuperada pela asa atrás do bordo de fuga (Veldhuis, 2005). A velocidade da
esteira entra no VLM nos pontos de controle e nos vórtices ligados:

- a sustentação das faixas sopradas sobe com a pressão dinâmica local, e o
  `cl` que entra na polar do XFOIL é o **local** (Reynolds também maior);
- o arrasto induzido passa a ser calculado no **campo próximo** (forças nos
  vórtices ligados), porque o plano de Trefftz não vale com a esteira da hélice;
  sem hélice os dois métodos batem em ~1 %;
- profundor e leme soprados ganham eficácia (aparece no dCm/dδ).

**Modelo da esteira** (`performance.slipstream.model`): `disco` (padrão) é o
disco atuador uniforme acima; `bemt` usa as mesmas integrais com a
distribuição radial do elemento de pá da hélice de Desempenho › Hélice
(diâmetro, passo, pás, fator de corda): a velocidade induzida axial e o swirl
saem da tração e do torque de cada anel, quase nada perto do cubo, pico entre
0,5 e 0,8 R e zero na ponta. As formas são normalizadas, então tração, vazão e
torque totais são os do disco; muda onde a asa e o profundor recebem a esteira.
O gráfico *Perfil radial* compara os dois modelos no bordo de ataque da asa.

**Eixo curvo e força normal** (`curved`, `normal_force`, ligados por padrão):
o jato sai do disco na linha de tração e vai se alinhando com o escoamento
livre, com ângulo local `atan(V sen α / (V cos α + Δu))` (o mesmo em β); atrás do
bordo de fuga da asa ainda desce com o downwash **calculado pelo próprio VLM**
ao longo do eixo (ferraduras da asa, média de dois pontos a ±R/4; inclui
torção, flape e efeito solo); a estimativa `dε/dα = 2a/(πA)` fica só como
recurso fora do VLM. O VLM refaz a esteira em cada α, então a empenagem soprada deixa de ser superestimada em α
alto. A força normal da hélice, `N = 0,6·ρA(V+v_i)V sen α` no disco, soma em CL e,
com a hélice à frente do CG, reduz a estabilidade em arfagem e em guinada. O
gráfico *Eixo da esteira* mostra o tubo em alguns α na vista lateral.

A aba compara a aeronave com e sem a esteira na velocidade escolhida (a de
rotação na decolagem é onde o efeito é maior): CL, CD, CM, CLmax, Cmα,
eficácia do profundor, q médio no profundor e a carga na envergadura. A caixa
*Incluir a esteira na análise completa* liga a esteira em Polar e
estabilidade, Estol e na decolagem, na velocidade de referência da análise 3D
(`performance.slipstream`). Diâmetro, tração e rpm em zero vêm do modelo de
propulsão (o rpm só do modelo elétrico). Com a esteira ligada, Polar e
estabilidade gera também a distribuição na envergadura **sem** a hélice no
mesmo α (`distribuicao_envergadura_sem_helice.png`, numa varredura curta até
esse α) e as duas sobrepostas
(`distribuicao_envergadura_comparacao_helice.png`): em cima `cl` local e
`clmax`, embaixo a carga real `cl·c·q/q∞`, com a faixa da esteira sombreada.
No gráfico com hélice, o `cl` dentro da esteira é referido à pressão local
(maior), por isso fica menor, enquanto a carga sobe. Limitações: a esteira segue a linha
de tração, sem se curvar com α nem com o downwash; refine `n_span` da asa para
ter várias faixas dentro do disco.

### Dimensionamento dos comandos (`aircraft/control_sizing.py`)

Página **Aeronave (3D) › Controle › Dimensionar comandos**. Para a asa e a
empenagem que já existem, procura corda móvel, trecho da envergadura e curso de
aileron, profundor e leme com a menor área móvel e o menor servo que cumprem:

| Comando | Requisito |
|---|---|
| Profundor | aceleração mínima em torno do trem em V_R; trimagem do voo lento ao rápido, carregado e vazio, dentro da fração do curso |
| Profundor (opcional) | alcançar o CLmax com o curso, ou acabar o curso 1° antes dele, em voo lento e reto |
| Aileron | tempo máximo para 30° na aproximação; pb/2V mínimo |
| Leme | vento de través na rotação dentro da fração do curso |
| Todos | torque de charneira dentro do servo, se informado |

**Elevon (asa voadora).** Em *Arfagem e rolamento*, o **Automático** usa elevon
quando a aeronave não tem empenagem horizontal; também dá para escolher à mão.
Uma só superfície na asa cumpre os requisitos do profundor e os do aileron, e o
programa escolhe a corda, o trecho, o curso total e quanto dele fica para arfar
e para rolar (a soma cabe no batente). Entram na conta:

- a sustentação perdida ao cabrar: o momento útil é o em torno do ponto neutro,
  Cm_δ + SM·CL_δ;
- o rolamento partindo da deflexão que já trima a aproximação, onde o flape
  rende menos;
- o servo com o curso total, porque ele move os dois modos.

O resultado mostra a deflexão de trimagem na aproximação, o CL que ela tira e a
margem estática (com aviso abaixo de 3 %). Ao aplicar, os comandos da asa no
mesmo trecho dão lugar ao par `elevon_arfagem` (simétrico) e `elevon_rolagem`
(antissimétrico), que as outras análises usam como profundor e aileron. A página
Charneira e servos trata o par como um comando só.

O VLM é linear na deflexão: a superfície é dividida em 12 trechos, resolvida em
6 posições da dobradiça, e cada candidato vira uma soma (milhares por segundo).
O escolhido é conferido no VLM completo e o torque final é o da análise de
charneira. A eficácia dos flapes usa uma curva de projeto para flape simples,
calibrada pelas polares defletidas quando a análise completa as calculou. O
tempo para 30° considera só o rolamento; no voo simulado, a guinada adversa
aumenta esse tempo em cerca de 10 a 15 %.

**Tamanho da empenagem.** Se nenhum profundor ou leme cumprir os requisitos, a
busca muda a área da empenagem (padrão: de 70 a 160 % da atual) e fica com a
menor mudança que resolve. A forma e o ponto de 1/4 da corda da raiz não mudam.

- *Horizontal*: maior dá mais momento para rodar e trimar.
- *Deriva*: maior dá estabilidade direcional, mas piora o través, porque aponta
  mais para o vento. Por isso entra um Cnβ mínimo (padrão 0,05 /rad, editável),
  já descontada a fuselagem pela fórmula de Munk. Se o vento pedir deriva menor
  e a estabilidade pedir maior, a empenagem fica como está e a figura "Tamanho
  da empenagem" mostra o compromisso e o través que o leme segura.

**Massa e CG ao aplicar.** Quando uma página aplica uma geometria nova (comandos,
endplate, winglet, asa corrigida ou otimizada), a massa vazia e o CG que você informou
recebem só a diferença das superfícies que mudaram, com as massas por m² de Estrutura
(`structure/mass_change.py`). Enflechar não muda a massa, mas leva o CG junto. A
longarina entra quando a análise de Estrutura a dimensionou. Desligue em *Geometria ›
Atualizar massa e CG*. A planilha de Peso e balanceamento não muda sozinha.

**Curso diferente para cabrar e para picar** (opção). Rotação, aproximação e
estol definem o curso para cabrar; para picar fica só o que a trimagem pede, no
mínimo 5°. Na Geometria a coluna *curso p/ cima* guarda o curso com o bordo de
fuga para cima (0 = igual ao de baixo). Trimagem, 6-DOF, voo simulado, charneira
e rotação respeitam os dois.

**Leme nos endplates** (opção, desligada por padrão). Usa os endplates da
Geometria ou, se a aeronave não tem superfície vertical, cria um par na ponta da
asa com a menor altura que cumpre: derrapagem ao rolar até 45° com o curso todo
(padrão 12°) e Cnβ mínimo (padrão 0,02 /rad). A derrapagem sai das equações
látero-direcionais linearizadas na aproximação, com o leme cancelando a guinada
do rolamento; num caso de teste deu 12,0°, contra 12,6° no voo simulado. O lado
pode ser centrado, para cima, para baixo ou o que resolver com menos altura.
O vento de través só entra se você informar um: endplate dá pouco braço ao leme.
Para ver o leme trabalhando, ligue *Usar o leme para coordenar o rolamento* no
Voo simulado. Ao aplicar, os endplates entram junto.

**Aplicar na Geometria** troca os comandos marcados na aeronave ativa e
**Desfazer** devolve os anteriores. Se um requisito não couber nos limites, a
página diz qual e o que mudar na aeronave.

### Voo simulado em 3D (`aircraft/flight_show.py`, `gui_qt/flight3d.py`)

Página **Aeronave (3D) › Desempenho › Voo simulado em 3D**. Capítulos: decolagem
(6-DOF com trem e efeito solo), período curto, rolamento, dutch roll, fugoide,
espiral, rajada, esteiras, progressão do estol, estol em voo e pouso.

**Vento e rajada.** O través e a rajada da pista (os campos da Simulação 6-DOF)
valem na decolagem e no pouso; as birutas apontam para onde o vento sopra. No
pouso o piloto vem em caranguejo, tira o ângulo com o leme no arredondamento e
baixa a asa do lado do vento. No capítulo Rajada, uma rajada 1−cos vertical e
outra lateral atingem a aeronave em cruzeiro com os comandos presos: o quadro dá
o fator de carga, a folga até o CLmax e a inclinação. A rajada chega à aeronave
inteira de uma vez (sem o atraso de penetração), o que é conservador.

**Comparar duas aeronaves.** *Guardar este voo*, mudar a Geometria e simular de
novo, ou *Outra aeronave…* para abrir um arquivo: as duas voam lado a lado no
mesmo instante de cada capítulo, com os números A × B e as curvas de B em amarelo
tracejado. Na pista a distância entre elas é a real; em voo ficam emparelhadas,
e a diferença de altura e velocidade está nos números.

| Na vista | O que mostra |
|---|---|
| Asa colorida | cl/clmax de cada seção; listrado = estolada |
| Tufos | retos com o escoamento preso, soltos na faixa estolada |
| Folha azul e vórtices | esteira da asa; as setas são o downwash na empenagem |
| Faixa rosa | esteira viscosa da asa (perda de pressão dinâmica) |
| Hélices verdes | jato da hélice |
| CG e PN | centro de gravidade e ponto neutro |
| Eficácia | comando em relação a α de 4° sem jato: cai no estol, sobe com o jato |

Controles: espaço reproduz ou pausa, ← e → andam um quadro (Shift: 10), Page
Up/Down trocam de capítulo, arrastar gira a câmera e a roda aproxima. A
velocidade vai de 0,1× a 2×. **Exportar vídeo** precisa do ffmpeg no PATH.

A perda de aileron e profundor no estol é a resposta do VLM com as polares das
seções a uma deflexão, em cada α. No estol em voo, cada semiasa usa o α dela
(rolamento e a diferença de incidência informada): depois do clmax a asa que
desce perde sustentação e a queda pode se alimentar sozinha. No estol o manche
fica todo atrás e um piloto com 0,25 s de reação pede inclinação para os dois
lados (*Teste de controle no estol*). Com o estol na raiz a aeronave costuma
obedecer; com o estol na ponta o aileron fica na região descolada, o
amortecimento de rolamento inverte e ela cai de asa sem comando. Se o estol da
raiz se espalha até o aileron (asa que estola quase toda junta), o controle
também se perde. O resultado sai da geometria, nada é imposto. "Não obedece" quer
dizer que passou mais de 10° da inclinação pedida; "responde pouco", que quase não
inclinou. Limites: sem histerese, flexibilidade ou parafuso desenvolvido.

Esteiras e progressão do estol são varreduras lentas de α, sem dinâmica. A posição
da hélice é a da página Hélice (esteira). Sem OpenGL 3.3 a vista usa um desenho
simplificado.

### Corrigir o estol (`aircraft/stall_fix.py`, `pipelines/stall_fix.py`)

Página **Aeronave (3D) › Aerodinâmica › Corrigir o estol**. Faz o mesmo ensaio do
Voo simulado, com a assimetria para os dois lados. Se a aeronave não obedece ao
aileron, procura a menor mudança que resolve:

| Mudança | O que mantém |
|---|---|
| Torção linear da raiz à ponta | planta da asa |
| Ponta mais larga | área e linha de 25 % da corda |
| Torção e ponta mais larga | área; metade do caminho em cada uma |
| Outro perfil do aileron à ponta (se informado) | planta e torção |

Cada opção mostra carga útil, L/D e V de estol, com a mesma massa no ensaio. A
recomendada é a de maior carga útil. A vista 3D compara a atual (A) com a opção
(B), e **Aplicar na Geometria** troca a asa, com **Desfazer**. Massa e CG acompanham.

A busca usa a asa em malha leve (30 faixas × 8 painéis) e só o que ela achar é
confirmado na malha da análise. No fim, o programa testa também limitar o curso
para cabrar, sem mexer na asa. Essa saída entra na lista como as outras, com
Aplicar, depois de conferir se a aeronave ainda roda na decolagem e trima a
aproximação; se não couber, aparece como *não use assim*, com o motivo. Além do último α da
tabela, o voo segue uma placa plana, cujo centro de pressão recuado empurra o
nariz para baixo.

### Momento de charneira e servos (`aircraft/hinge.py`)

Subaba **Aeronave (3D) › Charneira e servos**. VLM com ≥ 12 painéis na corda
nas superfícies com comando; a força de cada painel atrás da dobradiça (o
painel que a atravessa conta só pela parte de trás) faz momento em torno da
linha de articulação: `Ch = H/(q·Sc·c̄c)`, positivo com o bordo de fuga para
baixo/direita. Varre α e δ (±máx, ±metade, 0), ajusta `Ch0 + Chα·α + Chδ·δ` e
dá o maior |H| na velocidade de dimensionamento (VD por padrão). Torque do
servo = |H|máx × (braço do servo / braço do horn) × fator de segurança, em
N·m e kgf·cm. O VLM é potencial: o `fator viscoso` (0,6–0,9 em perfis finos
a baixo Reynolds) reduz o Ch; 1 é conservador. Com a esteira da hélice ligada,
as superfícies sopradas sentem a pressão dinâmica maior. Conferência: numa
superfície com 25 % de corda móvel, Chα ≈ −0,005/° e Chδ ≈ −0,013/°, na faixa
da teoria de perfil fino.

### VLM com numba

A matriz de velocidades induzidas (`m × n` pares ponto–ferradura) é montada
por um núcleo compilado com numba (`aircraft/vlm_kernels.py`), paralelo nas
linhas e sem arrays temporários: ~30× mais rápido que o numpy numa malha de
1300 painéis. Sem numba (ou com `AERO_NO_NUMBA=1`) o numpy é usado; os dois
batem em 1e-15 (`tests/test_vlm_audit.py`).

### Relatório consolidado do projeto (LaTeX)

**Arquivo › Relatório consolidado do projeto** (`Ctrl+Shift+E`, ou o botão
no Painel do relatório) junta um documento LaTeX na ordem do fluxo do
relatório de aerodinâmica:

1. metodologia e parâmetros; 2. seleção do perfil; 3. otimização;
4. sensibilidade construtiva; 5. **validação 2D com CFD**; 6. geometria da
   aeronave (dados de referência, estações, comandos, planta);
7. polar da aeronave; 8. polar de arrasto; 9. esteira da hélice e carga com e
   sem a hélice; 10. winglet; 11. estol; 12. downwash no profundor;
13. estabilidade estática; 14. ventos laterais e látero-direcional;
15. autoridade de controle; 16. estabilidade dinâmica; 17. decolagem e carga
   útil; 18. cruzeiro e desempenho; 19. diagrama V-n.

Extras fora do padrão: flape 2D, charneira e servos, peso e balanceamento,
estrutura, carga útil por perfil. As seções que entram são escolhidas no
Painel do relatório (a escolha fica salva).

**Os resultados ficam guardados.** Cada análise, ao terminar bem, grava as
suas seções em `outputs/relatorio_secoes/<seção>/` (texto, figuras e as
condições da análise naquele momento). O relatório junta o último resultado de
cada seção, inclusive de sessões anteriores; quando a mesma seção vem de duas
abas (ex.: autoridade de controle pela análise de voo ou pela completa), vale
a mais recente. O painel mostra de quando é cada uma. Cada seção começa com
**Condições da análise** (os parâmetros que determinaram o resultado) e a data.

**CFD:** lido da pasta da última polar do OpenFOAM. Com o *Relatório completo
da simulação* gerado na aba, entram as tabelas e figuras dele (malha, y⁺,
resíduos, monitores, RANS × XFOIL, Cp, GCI); sem ele, entra a tabela de
coeficientes por ângulo e um `[completar]` pedindo o relatório completo.

Só entram as seções com resultado. A pasta escolhida recebe
`relatorio_projeto.tex` (sumário, lista de figuras e de tabelas), `secoes/`
com um `.tex` por etapa, numerados na ordem, para entrar com `\input` no
relatório da equipe, `figuras/` (prefixadas pela seção) e `pacote/`, com cada
tabela e cada figura num `.tex` próprio (ambiente completo, legenda e rótulo)
e um `pacote/indice.tex`, para colar no template da equipe; a largura das
figuras do pacote é a macro `\fglargura` (padrão `\linewidth`). Figuras e tabelas são numeradas pelo LaTeX
(`\caption` + `\label`), e cada seção cita as suas pelo número ("Os resultados
desta etapa estão na Tabela 2 e nas Figuras 1, 2 e 3"). Com o padrão de
relatório das figuras ligado, entra a cópia vetorial em PDF. As legendas levam
notação matemática (C_L, α). Tabelas em `booktabs` com vírgula decimal; a
discussão de engenharia fica como `[completar]`. Se houver `latexmk` ou
`pdflatex` no computador, o PDF é compilado na hora; senão, compile no Overleaf
ou no seu editor.

Cada análise de voo também grava `outputs/aircraft/voo/latex/` por conta
própria.

### Figuras no padrão do relatório

No Início, a caixa **Figuras dos relatórios** liga o padrão de relatório.
Com ele, **toda** figura gravada em arquivo, de qualquer módulo, sai:

- com a mesma largura no documento (15 cm por padrão), de modo que as fontes
  ficam no tamanho real quando a figura entra com essa largura
  (`\includegraphics[width=15cm]{…}`);
- com uma fonte só (serifada STIX, que combina com o LaTeX, ou sem serifa) em
  três níveis: eixos no tamanho base, títulos 1 pt maiores, marcas e legenda
  1 pt menores;
- com rótulos em notação matemática: `CL` → C_L, `CLmax` → C_L,max,
  `CDref` → C_D,ref, `CL/CD`, `Cp`, `alpha`/α, `x/c`;
- nos formatos marcados (PNG a 300 dpi + PDF vetorial por padrão; SVG
  opcional).

A figura é ajustada só durante a gravação e volta ao que era: os gráficos
na tela não mudam. Desligado, as figuras saem como antes.

```yaml
figures:
  report_style: true
  width_cm: 15.0
  font_family: serif        # serif | sans-serif
  font_size: 10.0
  formats: [png, pdf]       # png, pdf, svg
  dpi: 300
  math_labels: true
```

### Efeito solo, pelo método das imagens

O módulo 5 não usa fator empírico: quando o efeito solo está ligado, a aeronave
inteira é **espelhada abaixo do plano do chão** e o sistema-imagem é resolvido
junto com o real. A condição de parede — velocidade normal nula sobre o solo —
passa a ser satisfeita exatamente.

A regra de reflexão da vorticidade num plano é: componentes tangenciais
invertidas, componente normal preservada. Para um filamento isso equivale a
espelhar as extremidades e inverter a circulação.

A diferença em relação ao fator de Wieselsberger do módulo 4 não é de precisão,
é de **abrangência**. O fator só reduz o arrasto induzido; o método das imagens
muda a solução inteira:

| | fator empírico | método das imagens |
|---|---|---|
| Arrasto induzido | reduz | reduz |
| `CL` no mesmo ângulo | inalterado | **cresce** (tipicamente 10–20 %) |
| Distribuição na envergadura | inalterada | **muda**, fica mais carregada no centro |
| Ângulo de estol | inalterado | **antecipa** |
| Momento e trimagem | inalterados | mudam |

Vale destacar o resultado menos intuitivo, e que só aparece porque o cálculo é
feito de verdade: **perto do chão o estol acontece em ângulo menor**. A asa
carrega mais para o mesmo ângulo, então a seção crítica alcança o próprio
`clmax` antes. Um fator sobre o arrasto induzido jamais mostraria isso.

O custo é uma segunda varredura de alpha: o programa resolve a aeronave duas
vezes, em ar livre e em efeito solo. A corrida de decolagem usa a segunda; o
segmento de subida usa a primeira, porque nesse momento a aeronave já saiu do
efeito do chão.

Longe do solo o sistema-imagem converge para o resultado de ar livre — a 50 m
de altura a diferença em `CL` fica abaixo de 0,2 %, o que é a verificação de
consistência do método.

### Onde configurar cada coisa

A subaba **Missão › Decolagem** reúne pista, atmosfera, altura da asa,
propulsão e critérios de decolagem da análise completa da aeronave. Esses campos
são compartilhados com Missão › Carga útil — alterar em um lugar altera no outro, de modo
que nunca existem duas verdades em paralelo.

| Vem da **aeronave modelada** | Vem dos **campos da aba** |
|---|---|
| Área alar, envergadura | Pista, margem, altitude, temperatura, vento |
| Massa vazia | Altura da asa, atrito, atitude de corrida |
| `CLmax` e ângulo de estol | Tração estática, curva de bancada, instalação |
| Eficiência de envergadura | `V_rotação/V_estol`, `V_subida/V_estol`, subida mínima |
| Arrasto de perfil e parasita | Teto da busca de carga |

Pela linha de comando, os mesmos valores:

```bash
python main.py aircraft --runway 60 --altitude 600 --static-thrust 35 \
                        --headwind 2 --friction 0.08 --min-climb 1.5
```

### Definindo a aeronave

Três caminhos, todos equivalentes no fim:

**Editor na interface.** Aba *5 · Aeronave completa*: tabela de seções com
`y`, corda, recuo, torção, diedro e perfil; botões para adicionar e remover
seções e superfícies; desenho da planta atualizando junto.

**Arquivo YAML.** `config/aeronave.yaml`, versionável e editável em texto:

```yaml
name: meu_aviao
cg_x: 0.085
empty_mass_kg: 3.0
surfaces:
  - name: asa
    kind: wing
    position: [0.0, 0.0, 0.0]
    n_span: 18
    n_chord: 6          # sobe sozinho (até 16) se as faixas ficarem estreitas demais
    sections:
      - {y: 0.00, chord: 0.32, twist: 0.0, dihedral: 2.0, airfoil: E423}
      - {y: 0.70, chord: 0.32, twist: 0.0, dihedral: 2.0, airfoil: E423}
      - {y: 1.10, chord: 0.22, offset: 0.05, twist: -2.0, airfoil: NACA2412}
```

**Importação do XFLR5.** Lê o `.xml` do plano diretamente:

```bash
python main.py aircraft --import-xflr5 meu_projeto.xml
```

A conversão respeita o bloco de unidades do arquivo — projetos em milímetros
lidos como metros passariam despercebidos nos coeficientes, que são
adimensionais, e só apareceriam como absurdo na carga útil.

### Como rodar

```bash
python main.py aircraft
python main.py aircraft --plane config/aeronave.yaml --velocity 14
python main.py aircraft --inviscid            # só VLM, quase instantâneo
python main.py aircraft --no-payload
python main.py aircraft --optimize --opt-iterations 25
```

### Otimização automática da configuração

`--optimize` busca a combinação de **torções, cordas, envergadura e incidência
do profundor** que maximiza a carga útil. Não é otimização de perfil — isso é o
módulo 2 — e sim de como a asa é montada.

As três exigências puxam em direções diferentes, e é essa disputa que a busca
resolve:

- a distribuição **elíptica** minimiza o arrasto induzido, mas carrega a ponta e
  tende a fazer o estol começar lá;
- **washout** conserta o estol e piora o induzido;
- a **trimagem** consome sustentação da asa.

Restrições impostas por penalidade: envergadura e área máximas, margem estática
dentro de uma faixa utilizável, e início do estol na metade interna da
semienvergadura. Configure-as em `performance.configuration_optimizer` — em
particular, **sem um limite de área a busca simplesmente aumenta a asa**, o que
está correto mas raramente é a pergunta.

O ponto de partida disputa em pé de igualdade: se a busca não o superar, é ele
que sai como resultado.

### Saídas

```
outputs/aircraft/
├── tables/     polar 3D, distribuição na envergadura, geometria
├── plots/      planta, polar, distribuição, progressão do estol,
│               decomposição do arrasto
├── plots_otimizada/   os mesmos, para a configuração otimizada
├── reports/    relatorio_aeronave.html e relatorio_otimizacao_config.html
└── otimizada.yaml     a configuração encontrada, pronta para reusar
```

### Aferição do método

O solver é validado contra resultados analíticos, e os testes ficam em
`tests/test_aircraft.py`:

| Verificação | Resultado esperado |
|---|---|
| Envergadura infinita, uma ferradura | `cl → 2π·sen α` |
| Asa elíptica | fator de Oswald `e ≈ 1` |
| Asa retangular | `e < 1` e convergindo para ≈0,96 com o refino |
| `CD_i` × `CL²` | proporcionalidade |
| `CL_α` × alongamento | cresce com AR, sempre abaixo de 2π |
| Washout | descarrega a ponta e adia o estol |

### Limites honestos

- Escoamento potencial: sem separação, sem pós-estol, sem compressibilidade.
- A fuselagem entra por coeficientes (atrito de placa plana e momento de Munk),
  não por painéis — modelá-la em detalhe daria pouca precisão a este Reynolds.
- O `clmax` de cada seção vem do XFOIL, e herda as limitações dele em Reynolds
  muito baixo. O programa avisa quando o Reynolds local cai abaixo de 40 000.

### Curvatura do perfil no VLM

Um método de vórtices trabalha com painéis planos, e painel plano não sabe que
uma seção cambada sustenta a ângulo de ataque nulo. A correção entra como
**torção efetiva**: cada faixa é inclinada de `-alpha_L0`, o ângulo de
sustentação nula dos perfis que a envolvem, misturado na mesma proporção da
geometria.

O valor vem da polar do XFOIL quando existe — inclui o efeito da camada limite,
que reduz a curvatura efetiva perto do bordo de fuga — e da teoria de perfil
fino sobre as coordenadas quando não existe.

Conferido contra o XFLR5 (VLM2) numa asa voadora real de perfil refletido,
α = 0°, V = 14 m/s:

| | placa plana | com curvatura | XFLR5 |
|---|---|---|---|
| CL | 0,4013 | **0,5219** | 0,5251 |
| CDi | 0,01493 | **0,02472** | 0,02552 |

De 24 % de erro em CL para 0,6 %; de 41 % em CDi para 3 %. Como o arrasto
induzido vai com o quadrado do CL, o erro se propagava dobrado para a carga
útil e para a decolagem.

`analysis3d.camber_correction: false` desliga, só para comparar com resultados
antigos.

---

### Estabilidade látero-direcional

O mesmo VLM é resolvido com derrapagem e com taxas de rolamento e de guinada, e
daí saem as derivadas por diferença centrada:

| Derivada | Significa | Estável quando |
|---|---|---|
| `Cn_beta` | efeito cata-vento | **positivo** |
| `Cl_beta` | efeito diedro | **negativo** |
| `Cy_beta` | força lateral | sempre negativo |
| `Cl_p` | amortecimento em rolamento | sempre negativo |
| `Cn_r` | amortecimento em guinada | negativo |

Dois modos são avaliados a partir delas. O **espiral** exige
`Cl_beta·Cn_r − Cn_beta·Cl_r > 0`; violado, a aeronave não sai sozinha de uma
inclinação. O **dutch roll** usa a estabilidade direcional dinâmica,
`Cn_beta·cos α − (Iz/Ix)·Cl_beta·sen α`, que precisa ser positiva — e é o caso
raro em que efeito diedro **demais** piora o resultado.

O relatório separa a contribuição de cada superfície. Num projeto de asa
voadora, é isso que diz se o `Cn_beta` baixo vem de o *endplate* ser pequeno ou
de ele estar montado à frente do CG, onde trabalha contra.

Convenção de sinais: o solver usa `x` para jusante, e os valores publicados são
convertidos para a convenção aeronáutica (`x` para a frente). A conversão
inverte `Cy` e preserva `Cl` e `Cn`.

#### Até onde a derivada vale

A derivada é a inclinação da curva na origem, e citá-la só é legítimo enquanto a
curva for reta. Com `beta_max_deg`, o programa varre a derrapagem e sobrepõe a
tangente à resposta calculada, marcando onde as duas se separam por mais de 5 %:

| β | Cn | tangente | desvio |
|---|---|---|---|
| 2° | +0,00072 | 0,00072 | 0,05 % |
| 8° | +0,00285 | 0,00289 | 1,3 % |
| 20° | +0,00665 | 0,00722 | 7,9 % |

No modelo a curva entorta pelo fator `cos β`. Na aeronave real ela entorta
antes, quando a deriva estola — o que um método potencial não captura. O limite
reportado é, portanto, **otimista**.

#### Vento de través

Em voo livre um vento constante de través **não** produz derrapagem: a aeronave
voa em relação à massa de ar e apenas deriva em relação ao solo. Na corrida de
decolagem é outra história — as rodas prendem a trajetória à pista, o nariz
aponta na direção dela, e o vento lateral vira derrapagem de verdade:

```
β = arctan(V_través / V)
```

Com `crosswind_ms`, o programa avalia esse caso **na velocidade de rotação**,
que é onde a derrapagem é maior e a deriva ainda tem pouca pressão dinâmica, e
entrega os momentos em N·m — que é a forma de decidir se o leme (ou o elevon) dá
conta. Avisa quando a derrapagem sai da faixa linear ou passa de 15°, onde a
deriva real provavelmente já estolou.

```bash
python main.py aircraft --crosswind 4 --beta-max 20
```

### Correção do CLmax (`aircraft/clmax_correction.py`)

XFOIL e NeuralFoil erram o clmax para cima, e mais em perfil grosso. Em **Polar e
estabilidade › Correção do CLmax**:

| Opção | O que faz |
|---|---|
| Nenhuma (padrão) | valor direto do solver; o resumo mostra a faixa provável em voo |
| Calibrada com ensaios | clmax de cada seção × 0,95 (até 12 % de espessura), 0,89 (15 %), 0,78 (24 %) |
| Fator manual | o fator que você medir (por exemplo em Voo real) |

A calibração usa as sete asas do NACA TN 1270: o erro médio do CLmax cai de 17 %
para 1 %, com desvio de 2 %. Em perfil fino e Re de 200 a 300 mil, o Eppler 387
(TM-4062) dá 0,92 a 0,94 com o XFOIL e o S1223 (Guglielmo e Selig, 1997), 0,96. A
faixa mostrada é de ±5 %. Só a parte da curva perto do estol muda, então inclinação e
ângulo do pico ficam iguais, e estol, decolagem, carga útil e voo simulado seguem a
mesma tabela. Como as sete asas foram usadas no ajuste, a página Asas em túnel não é
mais uma conferência independente do CLmax com a correção ligada.

**Correção do arrasto de perfil** (`aircraft/drag_correction.py`, opção ao lado). Fator
de 1,11 a Re 250 mil (Eppler 387, TM-4062) a 1,22 a Re 4 milhões (TN 1270), reta em
log Re, voltando a 1 perto do estol. Nas sete asas o erro do CDmin vai de −18 % a −1 %
e o do L/D máximo, que não entrou no ajuste, de +12 % a +2 %. Entre 300 mil e 3 milhões não
há ensaio aqui: o fator é interpolado. Se já aplicou uma calibração de Voo real, rode o
Voo real de novo depois de ligar.

**Efeito solo sob demanda.** As páginas que só usam a polar livre não calculam mais as
três alturas do solo nem a carga útil; quem precisar completa a mesma análise.

### Superfícies de controle

Um comando é o **trecho atrás da linha de articulação** de uma superfície, entre
duas estações da envergadura dela — não uma peça separada:

```yaml
  controls:
  - name: aileron
    hinge_chord: 0.75      # dobradiça a 75 % da corda local
    y_start: 0.70
    y_end: 1.10
    antisymmetric: true    # o lado espelhado deflete ao contrário
    gain: 1.0              # negativo inverte o sentido nesta superfície
    max_deflection: 18.0
```

Comandos de **mesmo nome**, ainda que em superfícies diferentes, defletem
juntos: é assim que se monta um leme repartido entre dois *endplates*. O papel
de cada comando (arfagem, rolamento, guinada) é descoberto pelo eixo em que ele
age com mais força, não pelo nome.

Comandos **podem se sobrepor** no mesmo trecho, e um painel obedece a todos ao
mesmo tempo — as deflexões se somam. É exatamente o que um elevon é:

```yaml
  controls:
  - name: elevon_arfagem      # simétrico: os dois lados descem juntos
    hinge_chord: 0.75
    y_start: 0.30
    y_end: 1.25
    antisymmetric: false
    max_deflection: 20.0
  - name: elevon_rolamento    # antissimétrico: um sobe, o outro desce
    hinge_chord: 0.75
    y_start: 0.30
    y_end: 1.25
    antisymmetric: true
    max_deflection: 15.0
```

Os dois não se contaminam: o simétrico não produz rolamento e o antissimétrico
não produz arfagem. A trimagem escolhe o de arfagem; a taxa de rolamento sai do
de rolamento.

A deflexão **não move painel nenhum**: gira a normal dos painéis atrás da
dobradiça em torno do eixo dela, pela fórmula de Rodrigues. É o tratamento
linearizado clássico, o mesmo do AVL — a geometria da esteira fica intacta e a
solução continua sendo uma resolução linear só.

Convenção de sinal: positivo é bordo de fuga **para baixo** na horizontal e
**para a direita** na vertical. Daí saem, na convenção aeronáutica padrão:

| Derivada | Sinal esperado | Significa |
|---|---|---|
| `CL_delta` | positivo | profundor para baixo sustenta mais |
| `Cm_delta` | negativo | profundor para baixo abaixa o nariz |
| `Cl_delta` | negativo | aileron positivo rola para a esquerda |
| `Cn_delta` | positivo | leme positivo aponta o nariz à direita |

O relatório entrega três coisas que decidem projeto:

**Curva de trimagem** — a deflexão de equilíbrio em toda a faixa de ângulos,
com o curso disponível sombreado. Onde a curva sai da faixa, a aeronave não
trima: não é pilotagem, é curso que acabou.

**Rolamento em regime** — do equilíbrio `Cl_delta·delta + Cl_p·p̂ = 0` sai o
ângulo de hélice `pb/2V`, que é o número comparável entre projetos porque não
depende da velocidade. Abaixo de 0,07 a resposta ao aileron é lenta para esta
classe.

**Leme para o vento de través** — o fecho do caso da corrida: a análise
látero-direcional diz quanto momento a derrapagem produz, e aqui se vê se o
leme dá conta com curso de sobra.

#### Polar de voo equilibrado

Com `analysis3d.trim_control`, a polar deixa de ser resolvida com os comandos
neutros: em **cada ângulo** o comando de arfagem é defletido o quanto o
equilíbrio exige, e o CL, o arrasto e a distribuição na envergadura já saem com
essa deflexão dentro.

Numa asa voadora a diferença não é detalhe. O elevon defletido para cima
descarrega a ponta, reduz o CL disponível e antecipa o estol — e é essa polar,
não a solta, que descreve o avião que vai voar. Num caso de teste o CL a 12°
cai de 0,781 para 0,732 só por estar trimado.

```yaml
analysis3d:
  trim_control: auto     # ou o nome do comando; vazio deixa neutro
```

Dois cuidados que o módulo toma sozinho:

**A margem estática continua saindo do Cm com o comando neutro.** Na polar
trimada `Cm` vale zero em todo ponto por construção, e uma regressão sobre zeros
daria margem nula. Margem estática é, por definição, medida com o comando fixo.

**O ângulo de equilíbrio muda de significado**: passa a ser aquele em que o
comando fica neutro, que é a atitude para a qual a aeronave foi ajustada.

Se o curso acabar antes de equilibrar, a deflexão é limitada ao curso real e o
relatório avisa a partir de que ângulo isso acontece — entregar a deflexão que
faltaria esconderia justamente o problema.

**Polares com o comando defletido** (`analysis3d.flap_polars`, ligado por
padrão; caixa *Polares do XFOIL com o comando defletido* em Análise 3D). O VLM
já põe a deflexão na carga, mas o `clmax` e o ângulo do pico de cada faixa
vinham da polar do perfil sem deflexão, e um elevon para cima também baixa o
`clmax` da seção. Com a opção ligada, cada perfil coberto por comando ganha
polares do XFOIL com o flape simples defletido em −15, −10, −5, +5, +10 e
+15° na dobradiça do comando (mesmo tratamento do `GDES › FLAP`), em até três
Reynolds. Nas faixas com comando, o `clmax`, o ângulo do pico, o ângulo de
sustentação nula da correção não linear e o arrasto de perfil passam a ser
interpolados pela deflexão daquele ponto (fora de ±15° satura). O momento de
perfil continua o da polar sem deflexão, porque o do comando já sai do VLM.
Na primeira análise são mais polares no XFOIL; depois vêm do cache.

**Eficácia viscosa do comando.** O VLM põe o comando como curvatura de perfil
fino, que superestima um flape simples. Com as polares defletidas, o fator
`k = Δcl(XFOIL) / Δcl(perfil fino)` de cada comando (a 2° de α da seção, no
Reynolds do meio; τ de perfil fino ≈ 0,61 para dobradiça a 75 %) multiplica a
deflexão que entra no VLM na polar trimada, na aba Estol e na **rotação da
decolagem** (Desempenho em voo › Autoridade de controle, que mostra o fator).
Fora da faixa calculada o fator fica o da maior deflexão.

**Trimagem rápida.** Na varredura trimada com a correção não linear, cada
ângulo parte da deflexão prevista pela tendência dos anteriores e corrige pela
secante dos dois últimos solves; o ponto neutro (comando fixo) deixa de ser um
solve à parte: o Cm dele sai da mesma secante. Na aeronave de teste a polar trimada caiu
de 92 s para 43 s e a aba Estol trimada de 235 s para 97 s, com o mesmo
resultado (CL dentro de 0,001, margem estática igual).

A aba **Estol** também resolve a aeronave **trimada** pelo mesmo comando
(caixa *Aeronave trimada*, `stall.trimmed`), com as polares defletidas: numa
asa voadora o início e a ordem do estol mudam com o elevon de trimagem.

Duas ressalvas que o programa avisa sozinho. Acima de uns **15°** girar a normal
deixa de representar a física — a superfície real separa, a eficácia satura, e o
modelo continua linear prometendo mais do que o comando entrega. E o **momento
de guinada do aileron** sai do campo próximo, que é onde um VLM erra o arrasto
induzido: o sinal pode sair invertido em relação à guinada adversa real, então
vale como ordem de grandeza, não como previsão.

---

### Estrutura e massa

Com `structure.enabled`, a distribuição de sustentação da polar 3D vira
carregamento estrutural:

```
ℓ(y) = q·c_l(y)·c(y)   →   V(y) = ∫ ℓ   →   M(y) = ∫ V
```

A escala é ajustada para que a sustentação integre `n·m·g`, e o peso
distribuído da asa entra como **alívio inercial** — a longarina não carrega a
sustentação inteira, e sim a diferença. Como o alívio depende da massa que
ainda vai ser calculada, o módulo itera até convergir.

O dimensionamento escolhe a **peça mais leve do catálogo** que atende a cinco
critérios: flexão, cisalhamento, flecha da ponta, torção da ponta e encaixe
dentro da espessura do perfil. Quatro famílias de seção estão disponíveis e
podem ser combinadas na mesma busca:

| Família | Quando usar |
|---|---|
| `tube` | tubo circular — o caso comum, e o que se compra pronto |
| `elliptic` | perfil fino: concentrar altura rende muito mais inércia |
| `box` | caixa ou perfil C, mesas e alma de materiais diferentes |
| `rod` | barra maciça de madeira |

Seções mistas são tratadas por rigidez (`EI = ΣEᵢIᵢ`), e a tensão é verificada
**em cada material separadamente** — a alma de balsa frequentemente satura
antes das mesas de carbono. Tubos de parede fina são limitados também por
flambagem local (`σ_cr ≈ 0,3·E·t/R`); sem essa verificação a busca escolheria
sempre o tubo mais largo e mais fino do catálogo, que é o que amassa na mão.

Por que isso importa além da longarina: enquanto a massa vazia é um número
digitado, a otimização de configuração enxerga envergadura como grátis e sempre
quer a maior asa possível. Com `use_estimated_mass`, cada metro a mais aparece
como longarina mais pesada — e ela cresce mais que proporcionalmente, porque o
momento na raiz sobe com o quadrado do braço. É esse termo que cria o ótimo
interior.

```bash
python main.py aircraft --structure --spar tube,box --load-factor 3.0
python main.py aircraft --estimated-mass       # realimenta a carga útil
```

#### O que é dimensionado e o que é só massa

A distinção organiza a aba e evita uma expectativa errada:

| Item | Tratamento | Papel na asa |
|---|---|---|
| **Longarina** | **dimensionada** — o programa escolhe a peça e calcula margens | viga que corre na envergadura e segura a flexão |
| Revestimento | massa por área molhada | forma e transmissão de pressão |
| Nervuras | massa por área × nervuras/metro | dão forma ao perfil e sustentam o revestimento |
| Empenagens, fuselagem | massa por área / por metro | — |
| Itens fixos | pesados na balança | motor, ESC, bateria, servos, trem |

A nervura **não carrega flexão de envergadura** — isso é papel da longarina —,
então ela entra apenas como massa, estimada por `0,7 × (t/c) × c²` por nervura.
Dimensionar a nervura exigiria modelar a pressão local e o esmagamento do
revestimento, muito trabalho para pouca mudança no total. Já a longarina precisa
estar no laço: a massa dela é o que cresce quando a envergadura cresce.

Asa de núcleo de espuma: ponha zero nervuras por metro e leve a massa da espuma
para o revestimento.

#### Materiais próprios

Os materiais do catálogo trazem **admissíveis de projeto**, não resistências de
catálogo de fabricante. Um ensaio de flexão em três pontos da própria longarina
vale mais que qualquer tabela, e o programa aceita materiais próprios:

```yaml
structure:
  custom_materials:
    carbono_da_equipe:
      name: Carbono ensaiado pela equipe
      young_modulus: 95.0e9      # Pa
      shear_modulus: 4.5e9       # Pa
      tensile_allowable: 520.0e6 # Pa
      shear_allowable: 40.0e6    # Pa
      density: 1580              # kg/m³
```

Pela interface, o botão **"Materiais próprios…"** abre um editor que trabalha em
GPa, MPa e g/cm³, mostra o catálogo padrão ao lado para comparação e permite
duplicar um material padrão como ponto de partida. Um material com a mesma
chave de um padrão **substitui** o padrão.

As propriedades do material escolhido aparecem embaixo do seletor na aba e numa
tabela própria no relatório, junto com o papel de cada um na seção (mesa, alma,
tubo).

---

## 13. Interpretação dos resultados

### Três grandezas distintas — não confunda

| Grandeza | Responde | Onde ver |
|---|---|---|
| **Desempenho absoluto** | Este perfil é bom? | Métricas do perfil ideal, ranking TOPSIS |
| **Degradação relativa** | Quanto ele piora com este defeito? | Colunas `var_*_%` do detalhe por caso |
| **Robustez construtiva** | Quanto o desempenho depende da qualidade de fabricação? | Índice de sensibilidade, `1/(1+S)` |

Um perfil pode ter desempenho absoluto excelente e robustez péssima — típico
dos perfis muito arqueados e finos, de alta sustentação, cuja bolha laminar é
sensível a qualquer perturbação. **Para uma equipe com processo de fabricação
limitado, o segundo colocado robusto costuma render mais pontos que o primeiro
colocado frágil.** O gráfico `desempenho_vs_robustez.png` separa exatamente
essas duas dimensões: o quadrante superior direito reúne os perfis que são
simultaneamente bons e tolerantes.

### Como ler o ranking TOPSIS

- **Score próximo de 1** — o perfil está próximo da solução ideal em todos os
  critérios ponderados. Não significa "perfeito", significa "o melhor
  compromisso dentro do conjunto analisado e dos pesos adotados".
- **Diferença menor que ~0,05 entre os primeiros** — tecnicamente empatados.
  Decida por critérios adicionais: facilidade de construção, disponibilidade de
  dados experimentais, robustez construtiva.
- **Sempre confira a estabilidade.** Um líder com Top 1 = 82 % é uma escolha
  sólida; com Top 1 = 30 %, a liderança é um acidente dos pesos escolhidos.
- **Cheque o poder discriminante.** Um critério em que todos os perfis são
  praticamente iguais não influencia o ranking, por maior que seja seu peso.
- **Perfis inviáveis aparecem em cinza**, com o motivo. Verifique se o limite
  que os excluiu é realmente um requisito, e não um chute.

### Como ler os ganhos da otimização

- **Ganho positivo = melhora**, sempre — inclusive para métricas de minimizar e
  de alvo. Um `ΔCDref = +8 %` significa 8 % **menos** arrasto.
- Desconfie de um ganho grande isolado. Confira as demais métricas na tabela:
  a guarda de equilíbrio limita, mas não elimina, trocas desfavoráveis.
- Confira o **motivo da parada**. "máximo de N avaliações atingido" ou "tempo
  máximo" significa que ainda havia ganho disponível.
- Compare as geometrias no `.png`. Um perfil otimizado fisicamente estranho —
  bordo de fuga muito fino, curvatura excessiva no bordo de ataque — costuma
  ser difícil ou impossível de construir. Aperte as restrições geométricas.

### Cuidados gerais

O XFOIL é um método de painéis com camada limite integral, em escoamento **2D**.
Os resultados são **comparativos entre perfis** — a asa real tem efeitos 3D,
número de Reynolds variável ao longo da envergadura e interferência de fuselagem
que nada disto captura. Use a ferramenta para **escolher e ordenar**, não para
prever o desempenho absoluto da aeronave.

---

## 14. Configuração por arquivo

Tudo em `config/default_config.yaml`, editável pela GUI ou à mão:

```yaml
xfoil:
  executable: null          # null = autodetecção
  reynolds: 500000.0
  ncrit: 9.0
  panels: 220
  te_le_density_ratio: 1.15 # razão de painéis bordo de fuga / bordo de ataque
  max_iterations: 500
  retry_iterations: 1200    # nas re-tentativas automáticas

analysis:
  alpha_min: -10.0
  alpha_max: 25.0
  alpha_step: 0.25
  alpha_ref_min: 0.0
  alpha_ref_max: 8.0
  stall_criterion: hybrid
  bidirectional_sweep: true # melhora muito a convergência em α alto

topsis:
  configuration: wing
  normalization: vector
  weighting_method: expert
  metrics:
    CLref:   {criterion: benefit, weight: 0.30}
    CLmax:   {criterion: benefit, weight: 0.25}
    CDref:   {criterion: cost,    weight: 0.10}
```

Salvar e carregar configurações pela GUI: menu *Arquivo*. Também é possível usar
JSON — a extensão define o formato.

### Valores padrão

| Parâmetro | Padrão |
|---|---|
| Reynolds | 500 000 |
| Ncrit | 9 |
| Painéis | 220 |
| Razão de painéis BF/BA | 1,15 |
| Iterações XFOIL | 500 |
| α inicial / final / passo | −10° / 25° / 0,25° |
| Intervalo de referência | 0° a 8° |

Todos editáveis.

---

## 15. Missões

`config/missions.yaml` traz conjuntos coerentes de parâmetros prontos:

| Missão | Para quê |
|---|---|
| `carga_maxima` | Maximizar carga paga com decolagem em pista curta |
| `eficiencia_cruzeiro` | Circuito longo, muitas voltas |
| `asa_voadora_estavel` | Sem empenagem: CM como restrição de piso |
| `empenagem_horizontal` | Estabilizador convencional |
| `empenagem_invertida` | Estabilizador com carga negativa |
| `empenagem_vertical` | Deriva/leme, perfil simétrico |
| `construcao_artesanal` | Processo de fabricação pouco controlado: pesos da carga máxima (75%) + robustez construtiva no TOPSIS (25%), com defeitos ampliados e agregação pelo pior caso |
| `carga_trimada` | Carga máxima descontando o arrasto de trimagem, com docilidade do estol |
| `velocidade` | Circuito rápido: arrasto mínimo e pouco momento (preset do FoilGuard) |
| `stol_agressivo` | Decolagem e pouso curtos, operação perto do estol (preset do FoilGuard) |

```bash
python main.py missions                            # lista com descrições
python main.py selection --mission carga_maxima
```

Uma missão sobrescreve **apenas** os campos que declara; o resto é herdado de
`default_config.yaml`.

### Robustez construtiva dentro do TOPSIS

A métrica `robustness` (benefício) leva o resultado do módulo 3 para a seleção:
`robustness = 1/(1+S)`, com `S` o índice de sensibilidade construtiva calculado
com os defeitos do bloco `construction` da configuração (ou da missão). Quando
ela está habilitada com peso > 0:

1. um TOPSIS preliminar, com os mesmos critérios menos a robustez, ordena os
   perfis;
2. os `topsis.robustness_top_k` primeiros (padrão 15; 0 = todos) passam pela
   análise de defeitos, cerca de 10 a 15 polares XFOIL por perfil;
3. o ranking final é feito só entre eles, com todos os critérios. Os demais
   aparecem no relatório como fora do ranking, com a posição na
   pré-classificação; um critério calculado só para parte dos perfis decidiria
   por imputação.

Polares importadas sem geometria não têm como receber defeitos e ficam fora do
ranking final. O relatório ganha a seção *2.1. Robustez construtiva*, com a
robustez, o índice `S` e o defeito mais prejudicial de cada candidato.

Pesos de `construcao_artesanal`: CLmax 0,26, CLref 0,22, α_estol 0,15,
CL/CDref 0,08, CDref 0,04 (os da `carga_maxima` × 0,75) e robustez 0,25.

---

## 16. Linha de comando

```bash
python main.py                        # interface gráfica
python main.py check                  # verifica o XFOIL
python main.py demo --count 8         # gera perfis NACA de exemplo
python main.py missions               # lista as missões

python main.py selection [opções]
python main.py optimize  [opções]
python main.py sensitivity [opções]
python main.py mission [opções]
python main.py aircraft [opções]
python main.py flow PERFIL.dat [--alpha 6] [--lbm] [--lbm-reynolds 3000] [--no-bouzidi]
python main.py crosscheck [--profiles PASTA] [--no-xfoil]
python main.py flow PERFIL.dat --lbm --lbm-mesh fina --lbm-reynolds 200000 --backend cupy
python main.py flow PERFIL.dat --lbm-mesh media --lbm-reynolds 1e5 --sweep -2 12 2 --gpus todas
python main.py openfoam PERFIL.dat --re 200000 --alpha -2 14 2 [--to-selection] [--report]
python main.py openfoam PERFIL.dat --re 200000 --gci 4 --gci-ratio 1.4      # estudo de malha
```

Opções comuns:

```
--profiles PASTA         pasta de perfis
--only NOME [NOME ...]   analisar apenas estes perfis
--mission NOME           aplicar um perfil de missão
--reynolds VALOR         sobrescreve o Reynolds
--ncrit VALOR            sobrescreve o Ncrit
--panels N               número de painéis
--alpha-min / --alpha-max / --alpha-step
--workers N              processos paralelos (0 = automático)
--no-cache               ignora o cache
--no-plots / --no-report
--config ARQUIVO         outro arquivo de configuração
--log-level DEBUG|INFO|WARNING|ERROR
```

Específicas:

```
selection    --export csv|xlsx|both     --optimize-weights
optimize     --algorithm ...            --max-iterations N   --max-time SEGUNDOS
sensitivity  --worst-case               --realizations N
             --chord-mm MM              --rib-spacing-mm MM
mission      --runway M                 --altitude M
             --empty-mass KG            --wing-area M2       --span M
             --static-thrust N          --thrust-curve CSV
             --headwind MS              --friction MU        --min-climb MS
aircraft     --plane YAML               --import-xflr5 XML
             --velocity MS              --n-reynolds N
             --alpha3d-min / --alpha3d-max
             --inviscid                 --no-payload
             --optimize                 --opt-iterations N
```

---

## 17. Desempenho, cache e paralelismo

### Cache

Cada análise é indexada pelo hash SHA-256 da geometria mais todos os parâmetros
que afetam o resultado (Re, Ncrit, painéis, faixa de α, transição…). Parâmetros
idênticos **nunca** reexecutam o XFOIL. Alterar qualquer um invalida a entrada
automaticamente.

Limpar: menu *Ferramentas → Limpar cache*, ou apague `outputs/cache/`.

### Paralelismo

Cada instância do XFOIL roda em **seu próprio diretório temporário** — o XFOIL
grava arquivos com nomes fixos, e duas instâncias no mesmo diretório se
corromperiam. Com isso, o paralelismo é seguro. `n_workers: 0` usa
`núcleos − 1`.

### Escala

A arquitetura foi projetada para 10, 100, 500 ou mais de 1000 perfis sem
reescrita: cache em disco, processamento paralelo, arrays NumPy comprimidos,
e a versão enxuta `scores_only()` para os milhares de laços da análise de
sensibilidade dos pesos.

Ordem de grandeza (8 núcleos, α de −10° a 25° com passo 0,25°): cerca de 5 a
15 s por perfil; 100 perfis levam de 2 a 5 minutos na primeira execução e
segundos nas seguintes, pelo cache.

### Resiliência

Nenhuma falha individual interrompe o lote. Falhas de convergência acionam
re-tentativa automática com mais iterações; se ainda assim falharem, o perfil é
registrado com `status="failed"`, aparece no relatório e a execução continua.
Cada análise deixa um log próprio em `outputs/logs/`.

---

## 18. Testes

```bash
pip install pytest
python -m pytest tests/ -v
```

A suíte cobre:

| Área | O que é verificado |
|---|---|
| **Geometria** | Selig e Lednicer, normalização, duplicatas, NaN, bordo de fuga aberto, auto-interseção, descritores |
| **Polares** | Parsing, sanitização, deduplicação, critérios de estol, ruído numérico, polar truncada, métricas de referência, ganho relativo |
| **TOPSIS** | Cada normalização, cada método de peso, vencedor conhecido, custo × benefício, critérios de alvo e de limite, dominância de escala, matrizes de auditoria |
| **Robustez dos pesos** | Combinações somando 1, Kendall-τ, frequências consistentes, otimização de pesos |
| **Otimizador** | Fidelidade do ajuste CST, suavidade de qualquer vetor válido, restrições, guarda de equilíbrio, NSGA-II |
| **Sensibilidade** | **Defeito de intensidade zero reproduz o perfil original**, intensidade crescente produz alteração coerente, geometria deformada permanece válida, índice e rankings |
| **XFOIL** | Montagem dos comandos, chave de cache, execução, falhas isoladas, lote, reanálise de falhas |
| **Pipelines** | Os três fluxos ponta a ponta, arquivos gerados, metadados, missões, serialização da configuração |

Os testes de integração usam um **duplo de teste** do XFOIL que reproduz o
protocolo real (lê comandos do `stdin`, lê o `.dat`, grava a polar no formato
exato). Isso valida tudo o que o software controla sem exigir o binário. Os
testes contra o XFOIL **verdadeiro** rodam automaticamente quando ele está
instalado e são pulados quando não está.

---

## 19. Solução de problemas

**"Executável do XFOIL não encontrado"** — rode `python main.py check` e siga a
seção 2.

**Muitos perfis não convergem** — reduza `alpha_max`, aumente `max_iterations`,
mantenha `bidirectional_sweep: true`, aumente `panels` para 240–280, ou aumente
`vaccel` para 0,02. Verifique também se as geometrias têm resolução suficiente
perto do bordo de ataque.

**Estol detectado em ângulo estranho** — veja se a polar está truncada
(`stall_method: truncated` nos metadados): nesse caso o valor é um limite
inferior. Aumente `alpha_max` ou troque o critério de estol.

**Um critério parece não influenciar o ranking** — consulte o diagnóstico de
escala no relatório. Poder discriminante baixo significa que os perfis são
praticamente iguais naquele critério.

**A otimização não melhora nada** — confira o motivo da parada. Se foi
"restrições violadas" em quase todos os candidatos, os limites estão apertados
demais para o perfil de partida. Se foi orçamento, aumente `max_iterations`.

**A interface não abre** — instale o Tkinter (seção 1) ou use a linha de comando.

**Resultados não mudam depois de alterar um parâmetro** — se o parâmetro não
faz parte da chave de cache (por exemplo, o intervalo de referência), a polar é
reaproveitada corretamente e só as métricas são recalculadas. Para forçar tudo,
use `--no-cache`.

---

## 20. Decisões de projeto

Desvios conscientes da especificação original, e por quê:

1. **`io/` renomeado para `iolayer/`** — `io` é módulo da biblioteca padrão do
   Python. Um pacote local com esse nome sombreia a stdlib e quebra importações
   internas do `pandas` e do `matplotlib` de forma difícil de diagnosticar.

2. **Camada `pipelines/` acrescentada** — a especificação colocaria a
   orquestração dentro da GUI. Separá-la permite usar exatamente o mesmo código
   pela interface, pela linha de comando e pelos testes; a GUI só fornece os
   callbacks de progresso.

3. **Critérios de alvo por desvio absoluto, não por `1/(|x−x*|+ε)`** — a forma
   inversa citada na especificação é fortemente não linear e faz um único
   perfil próximo do alvo dominar a coluna após a normalização. O desvio
   absoluto preserva a escala e produz a mesma ordem. A forma inversa continua
   disponível.

4. **Média geométrica na combinação híbrida de pesos** — a aritmética
   "ressuscitaria" um critério com peso de especialista quase nulo só por ele
   ter variância alta, que é exatamente a patologia que a especificação pede
   para evitar.

5. **Teto anti-dominância de 45 % por critério** — garantia adicional de que
   nenhum critério sozinho decide o ranking.

6. **Rugosidade modelada também como transição forçada** — deformar a geometria
   sozinha subestima grosseiramente o efeito. Em baixo Reynolds, o mecanismo
   dominante é a antecipação da transição laminar-turbulenta, que o XFOIL trata
   explicitamente.

7. **Guarda de equilíbrio na função objetivo** — resposta direta ao requisito de
   não aceitar ganhos desbalanceados: métricas relevantes que não são objetivos
   declarados são monitoradas e sua degradação é penalizada.

8. **Fechamento do bordo de fuga sobre a distribuição de espessura** — a
   correção ingênua (deslocar cada superfície por `Δ·x²`) faz as superfícies se
   cruzarem quando a abertura excede a espessura local, trocando um bordo de
   fuga aberto por uma geometria inválida. Aqui a correção age na espessura, com
   `max(0, ·)`, preservando exatamente a linha de curvatura média.

9. **Varredura bidirecional de α por padrão** — partir de α = 0 para cima e
   depois para baixo aumenta muito a taxa de convergência do XFOIL em ângulos
   altos, ao reaproveitar a solução anterior como condição inicial.

10. **Relatório em HTML autocontido** — sem dependência externa de renderização,
    comporta as tabelas largas da auditoria do TOPSIS e converte para PDF pelo
    próprio navegador quando necessário.

---

11. **Ideias incorporadas de um otimizador de referência** — o pré-filtro por
    modelo substituto, a rampa de restrições, a coerência de forma com a
    semente e as bandas de busca por região vieram da análise de um otimizador
    de asa voadora fornecido como referência. Foram **generalizadas**: no
    original eram específicas daquele caso (Cm ≥ 0, janela 4°–10°, perfil
    MH80); aqui funcionam para qualquer configuração e missão. A estratégia
    evolutiva (1+λ) e a hypermutation do original **não** foram adotadas — a
    evolução diferencial explora melhor com o mesmo orçamento de avaliações.

---

12. **Ideias incorporadas de um simulador de asa imperfeita** — o espaçamento
    físico de nervuras, as realizações de Monte Carlo com variabilidade entre
    vãos e o defeito de folga no bordo de fuga vieram da análise de um pipeline
    de simulação de imperfeições fornecido como referência. **Não** foi adotado
    o NeuralFoil como avaliador principal daquele pipeline: para este problema
    o XFOIL é superior, porque trata a transição laminar-turbulenta
    explicitamente — que é justamente o mecanismo dominante do efeito de
    rugosidade. O VLM 3D daquele projeto responde a uma pergunta diferente
    (custo na aeronave inteira, com arrasto induzido) e fica fora do escopo
    deste módulo, que compara perfis em 2D.

---

## 21. Módulos herdados do FoilGuard

### Polares prontas na seleção

A pasta de seleção aceita, junto com os `.dat`, arquivos de polar já
calculados: os `coef_<perfil>.txt` do FoilGuard, a saída `PACC` do XFOIL e os
CSV que esta ferramenta exporta em `outputs/coefficients`. Um arquivo é
tratado como polar quando tem cabeçalho com `alpha`, `CL` e `CD`; o resto
continua sendo lido como geometria. Separadores aceitos: espaço, tabulação,
vírgula ou ponto e vírgula (este último com vírgula decimal).

Cada polar pronta entra no TOPSIS como qualquer outra alternativa, sem rodar o
XFOIL. Uma pasta só com polares também funciona. Se a polar tiver o mesmo nome
de um `.dat` da pasta, ela aparece como `nome (polar)`.

O Reynolds de uma polar importada só é conhecido se estiver no cabeçalho do
XFOIL ou no nome do arquivo (`..._Re300000`). Sem ele o piso físico de arrasto
não é aplicado; só os pontos com `CD <= 0` são descartados. A geometria
também não existe: o perfil não entra no gráfico de geometrias nem na cópia
dos vencedores.

### Métricas novas

| Métrica | Definição | Tipo sugerido |
|---|---|---|
| `docility` | Queda relativa de CL nos 3° após o pico, convertida em [0, 1]: até 5% vale 1, 35% ou mais vale 0 | benefício |
| `CLt_trim` | CL que a empenagem precisa gerar para trimar o perfil (negativo = para baixo) | alvo 0 ou custo |
| `CD_trim` | Arrasto induzido da empenagem para trimar, referido à área da asa | custo |
| `CL_CD_trim` | Sustentação líquida (asa + cauda) sobre `CDref + CD_trim` | benefício |

**Trimagem.** As três métricas de trimagem vêm do equilíbrio de momentos em
torno do CG com uma empenagem de referência (`analysis.trim` ou o quadro
"Empenagem de referência" de Perfil (2D) › Seleção):

```
CM_ac + CL·(h_cg − h_ac) − η·V_H·CL_t = 0
CD_trim = η·(S_h/S)·CL_t² / (π·AR_t·e_t)
CL_líquido = CL + η·(S_h/S)·CL_t
```

Com os valores padrão (V_H = 0,5, S_h/S = 0,18, AR_t = 4, CG 5% da corda
atrás do CA), um perfil com CL = 1,2 e CM = −0,10 custa ~1 *drag count*;
um com CL = 2,0 e CM = −0,38 (típico de alta sustentação) custa ~62, exige
CL = −0,62 na cauda e perde 5% de sustentação líquida. A heurística `0,75·CM²` do FoilGuard foi abandonada:
ela errava a ordem de grandeza para perfis de momento pequeno e ignorava o
CG e o tamanho da cauda. O equilíbrio completo, com VLM, continua no
módulo 5.

**Docilidade sem dados.** Três camadas:

1. Se o CL ainda sobe no fim da faixa, a seleção reroda o XFOIL só para esses
   perfis, com `alpha_max` estendido em `analysis.extend_past_stall` graus.
2. Se mesmo assim o XFOIL não converge depois do pico, a docilidade é
   preenchida com a **média** do grupo (e não com o pior valor): é limitação do
   solver, não defeito do perfil.
3. Qualquer critério sem valor em mais de `topsis.max_missing_fraction`
   (padrão 50%) dos perfis sai do TOPSIS, os pesos restantes são
   renormalizados e o relatório registra a retirada.

### Módulo 6 · Escoamento 2D

**Método de painéis (Hess-Smith).** Fontes constantes por painel e um vórtice
uniforme, com condição de Kutta no bordo de fuga. Entrega Cp na superfície,
CL e CM¼ por integração de pressão, CL por Kutta-Joukowski (as duas
concordam dentro de ~2%, e a diferença é mostrada como verificação) e o campo
de velocidade com linhas de corrente. Instantâneo e invíscido: não prevê
arrasto nem estol. Aferido contra NACA 0012 (dCL/dα ≈ 0,12/°) e NACA 4412
(CM¼ ≈ -0,11).

**Túnel de vento LBM-LES.** Lattice-Boltzmann D2Q9 com modelo de subgrade de
Smagorinsky (Vreman quando a malha resolve a camada limite), em CPU ou GPU
(seção 22). Com
`numba` instalado roda num kernel compilado e paralelo; sem ele, em NumPy,
com resultado idêntico. Em relação ao original:

* o Reynolds é escolhido pelo usuário e define `tau` (antes `tau` era fixo);
* **contorno interpolado de Bouzidi**: cada enlace fluido → sólido guarda a
  fração `q` em que cruza a superfície real, e a população refletida é
  interpolada com ela. O perfil deixa de ser uma escadinha de células.
  Deslocando o perfil por frações de célula na malha, a variação de CL cai de ~22% para
  ~9% (NACA 2412, α = 5°, Re = 1000, 84 células na corda); o teste
  `test_less_sensitive_to_subcell_position` verifica isso;
* a força usa troca de momento nos enlaces, **sem** os fatores de calibração
  `/1,3` e `/50` que o original aplicava;
* **CL e CD são médias sobre ciclos completos** de desprendimento de vórtices
  (3 ciclos, comparados com os 3 anteriores, com tolerância de 3%). Uma
  oscilação que ainda decai é reconhecida como transitório de arranque e não
  conta como convergida; sem oscilação, compara-se a última travessia da corda
  com a anterior. A aba mostra o regime (periódico, com Strouhal f·c/U, ou
  estacionário) e se a média convergiu;
* saída de pressão fixa com camada esponja e paredes de deslizamento livre,
  o que elimina as reflexões nos cantos do domínio;
* o ângulo de ataque muda com a simulação rodando (a média recomeça).

Com 100 a 200 células na corda a malha resolve Reynolds da ordem de 10³.
Acima disso o LES mantém a simulação estável, mas a camada limite não é
resolvida: use o túnel para **ver** separação, esteira e desprendimento de
vórtices e comparar perfis entre si, não para tirar CL e CD de projeto. A
interface avisa quando o Reynolds pedido ficou limitado pela malha.

```bash
python main.py flow inputs/profiles_aircraft/EDVMOD2.dat --alpha 6 --lbm
```

**Escoamento no relatório da seleção.** Os vencedores ganham uma seção 8 no
relatório HTML com Cp e linhas de corrente por painéis (`flow.report_mode:
panel`, padrão, instantâneo) e, opcionalmente, o túnel LBM-LES
(`panel_lbm`, ~10 s por perfil com numba). O ângulo padrão é o meio do
intervalo de referência.

**Verificação de geometrias.** `python main.py crosscheck` (ou o botão na
Perfil (2D) › Escoamento 2D) compara, para cada perfil da pasta, o método de painéis com o XFOIL
em modo invíscido em α = −2° a 6°, e aponta:

| Verificação | Limite |
|---|---|
| CL painéis × XFOIL invíscido | rms > 0,06 |
| dCL/dα painéis × XFOIL | diferença > 8% |
| CM¼ painéis × XFOIL | diferença > 0,03 |
| CL por pressão × Kutta-Joukowski | > 5% |
| Quina fora do bordo de ataque | > 20° |
| Ruído de coordenadas (resíduo de ajuste cúbico local) | > 8·10⁻⁵ da corda |

Perfis limpos (NACA gerados, `.dat` com 4 a 6 decimais) ficam abaixo de
3·10⁻⁵ de ruído; coordenadas digitalizadas à mão costumam passar de 10⁻⁴. A
tabela vai para `outputs/rankings/verificacao_geometrias.csv`.

### Módulo 7 · Pré-dimensionamento

As calculadoras do FoilGuard numa só aba, alimentadas pelos perfis da última
seleção (botão *Importar perfis da seleção*):

A densidade sai da altitude e do desvio de temperatura (atmosfera ISA do
módulo 4), não de um ρ digitado. Os campos ficam salvos entre sessões
(`outputs/predimensionamento.json`) e entram na configuração quando ela é
salva. O botão *Enviar para Aeronave (3D) › Geometria* gera `config/aeronave_predimensionada.yaml`
(asa, empenagem horizontal, deriva por volume de cauda vertical 0,04,
comandos, CG e massa), copia o `.dat` do perfil para
`inputs/profiles_aircraft` e abre a aeronave em Aeronave (3D) › Geometria. *Exportar relatório
HTML* grava todos os cálculos da sessão com a curva de potência.

1. **Asa por missão:** varredura de corda × envergadura (carga, velocidade
   ou STOL), com ranking de todos os perfis importados.
2. **Asa trapezoidal 3D:** Oswald, arrasto induzido, L/D e CLα 3D.
3. **Decolagem:** tração por disco atuador e quanto arrasto a corrida tolera.
4. **Curva de potência e autonomia:** com Σ CD·S parasita e bateria LiPo.
5. **Ponto neutro, CG e empenagem:** volume de cauda pelos critérios de
   estabilidade e de trimagem no CLmax, com veredito.
6. **Longarina:** fator de segurança à flexão na raiz.

Correções em relação ao original: Oswald pela correlação de Raymer; momento
na raiz com sustentação elíptica (`nWb/3π`) em vez de carga concentrada a
`b/4`; gradiente de *downwash* `2a/(πAR)` em vez de 0,4 fixo; densidade do ar
única e editável (o original misturava 1,225 e 1,15 kg/m³).

São modelos de primeira ordem para enquadrar o projeto. Os módulos 4 e 5
fazem as mesmas contas com física completa; quando divergirem, valem os deles.

### O que ficou de fora

* **Lote de XFOIL e cache próprios do FoilGuard**: o executor do módulo 1 já
  faz isso, com paralelismo, re-tentativas e quarentena.
* **Estimativa de peso por componentes**: substituída pelo modelo de massa do
  módulo 5.

---

## 22. LBM a Reynolds alto: malha refinada e GPU

O túnel LBM agora roda em **níveis aninhados**: a resolução dobra a cada
nível em direção ao perfil, e só a região em volta dele tem a malha fina.
Três configurações prontas (campo *Malha* de Escoamento 2D, `flow.lbm_mesh` ou
`--lbm-mesh`):

| Malha | Células na corda | Níveis | Células (total) | Re com a camada limite resolvida |
|---|---|---|---|---|
| `rapida` | 256 | 3 | ~0,24 M | até ~2,5·10⁴ |
| `media` | 512 | 4 | ~0,6 M | até ~10⁵ |
| `fina` | 1024 | 5 | ~1,9 M | até ~4·10⁵ |

"Resolvida" aqui quer dizer ~8 células na espessura da camada limite
laminar (δ/c ≈ 5/√Re). Acima disso a simulação continua estável, mas troca
o modelo de subgrade para Smagorinsky e o resultado é qualitativo; a aba
avisa.

**Como funciona.** Escala convectiva (a velocidade de rede é a mesma em
todos os níveis e a viscosidade de rede dobra a cada nível fino) e
acoplamento vértice a vértice: o nível grosso impõe o anel externo do fino
(interpolação bilinear no espaço, linear no tempo, com a parte de não
equilíbrio reescalada por τ_f/(2τ_g)), o fino devolve ao grosso uma moldura
de duas camadas logo dentro da caixa, e o interior do grosso sob o fino
fica congelado (não custa nada e não "atravessa" o perfil). O perfil e o
contorno de Bouzidi ficam só no nível mais fino.

**Aferição.** NACA 0012, α = 6°, Re = 400, 128 células na corda, mesmo
domínio (7,5 × 4 cordas):

| Malha | CL | CD | Tempo (2 núcleos) |
|---|---|---|---|
| uniforme (0,49 M células) | 0,332 | 0,2165 | 159 s |
| 2 níveis (0,14 M) | 0,335 | 0,2171 | 27 s |
| 3 níveis (0,06 M) | 0,336 | 0,2174 | 19 s |

Diferença abaixo de 1,2% no CL e 0,5% no CD, com 6 a 8 vezes menos tempo.
O teste `test_refined_matches_uniform` repete a comparação em escala menor.

**Estabilidade com τ → 1/2.** O que foi preciso, e por quê:

* **Condição inicial potencial.** Partir de u uniforme com o perfil já no
  lugar é uma partida impulsiva que diverge com τ = 0,5002. O túnel parte do
  escoamento potencial do método de painéis (velocidade e pressão quase
  certas fora da camada limite).
* **Colisão regularizada na faixa das interfaces.** O anel do nível fino é
  reconstruído só com os momentos hidrodinâmicos; o salto para o BGK do
  interior gerava ruído em xadrez (2% de u, medido) que o BGK não amortece.
  Com 4 nós de colisão regularizada junto ao anel o ruído caiu 45 vezes.
* **Smagorinsky nos níveis grossos.** Longe do perfil o escoamento é
  irrotacional e o Vreman dá viscosidade nula; o Smagorinsky amortece o que
  sobra de ruído sem mexer no escoamento suave.
* **Faixa de viscosidade nos contornos do domínio** (entrada e paredes),
  onde os modos de canto cresciam.

Nos testes desta máquina (2 núcleos), a malha `fina` a Re = 2·10⁵ (NACA
4412, α = 6°, BGK + Vreman) rodou estável o meio segundo inicial de
simulação (0,5 travessia da corda) que coube no tempo de teste. Uma
simulação completa (≈ 20 travessias) não foi rodada aqui.

**Custo.** A malha `fina` faz ~1,7·10¹⁰ atualizações de célula por
travessia da corda. Ordem de grandeza para 20 travessias:

| Motor | Atualizações/s | 20 travessias |
|---|---|---|
| CPU numba, 2 núcleos (medido aqui) | ~2–4·10⁷ | 2,5–5 h |
| CPU numba, 8 núcleos | ~1·10⁸ | ~1 h |
| GPU CuPy (RTX de geração recente) | ~1–2·10⁹ | ~3–6 min |

O botão *Estimar custo* de Escoamento 2D calcula para a malha escolhida.

**GPU.** `pip install cupy-cuda12x` (ou a variante do seu CUDA). O motor
`auto` escolhe a GPU quando ela existe. Na GPU, colisão, subgrade e
propagação rodam em núcleos CUDA fundidos (um fio por célula, compilados na
primeira execução pelo NVRTC do CuPy), e o acoplamento entre níveis (anel,
moldura), a máscara e o contorno de Bouzidi também, um núcleo por operação: a
versão vetorizada disparava milhares de núcleos pequenos por passo grosso, e no
Windows o custo de lançamento dominava (GPU a ~25%). O passo fundido também se
autoverifica contra o vetorizado; com ele ativo o resumo mostra
`motor cupy (CUDA fundido)`. Na interface, o redesenho do túnel é adaptativo
(no máximo ~20% do tempo), porque desenhar segura a simulação. Antes de usá-los, o motor compara o
resultado com a versão vetorizada num caso pequeno, para todas as colisões e
subgrades; se divergir ou não compilar, usa a versão vetorizada (a mesma
testada em NumPy, mais lenta), e o resumo da malha mostra `motor cupy` em vez
de `motor cupy (CUDA)`. Aqui o código CUDA foi compilado sem erros, mas **não
foi possível executá-lo, porque esta máquina não tem GPU**: os números da
tabela acima para GPU são estimativa. Se algo falhar na sua placa, o motor
`numba` continua disponível.

**Polar em várias GPUs.** Quadro *Polar LBM* de Escoamento 2D, ou
`python main.py flow PERFIL.dat --lbm-mesh media --lbm-reynolds 1e5 --sweep -2 12 2 --gpus todas`.
Cada dispositivo roda um α inteiro, num processo próprio; os ângulos ficam numa
fila única e quem termina pega o próximo, então a placa mais rápida faz mais
pontos. A simulação não é dividida entre placas: os dados ficam na memória de
cada GPU e só CL, CD e o progresso voltam, por isso placas em PCIe x1 rendem
quase o mesmo que em x16. `--gpus` aceita `todas`, `0,1,2` ou `cpu`
(`cpu,cpu` divide os núcleos entre dois processos). A polar sai em
`coef_<perfil>_LBM_Re<Re>.txt` (`alpha CL CD CL_amp St convergiu`, só pontos
utilizáveis; os que divergiram ou foram cancelados aparecem no título do
gráfico) e pode ir para a pasta de seleção. `--snapshots` (ou a caixa
*Salvar figura do campo*) grava o campo de cada α.

**O que continua valendo.** O escoamento é 2D. A 10⁵ a transição na bolha
laminar é tridimensional; o LBM 2D mostra a topologia certa (bolha, recolamento,
desprendimento), mas o CD é incerto. Para números de projeto, XFOIL ou o
módulo 8.

## 23. Módulo 8 — CFD RANS com o OpenFOAM

Polares a partir de RANS 2D com o modelo **k-ω SST γ-Reθ** (`kOmegaSSTLM`,
Langtry-Menter), que modela transição e bolha de separação laminar.

**Instalação.** No Windows, pelo WSL:

```
wsl --install -d Ubuntu-22.04       (no PowerShell, uma vez)
sudo apt install openfoam           (dentro do Ubuntu: OpenFOAM v1912,
                                     a versão testada)
```

O programa encontra o `etc/bashrc` sozinho (ou informe em
`flow.openfoam_bashrc`) e chama `wsl -e bash -lc ...`. No Linux, roda nativo.
*Verificar instalação* em Validação › CFD, ou `python main.py openfoam X.dat --re 1 --check`.

**Malha.** Gerada pelo próprio programa (sem blockMesh): estruturada em C,
linhas saindo da parede na normal (curvas de Hermite), bordo de fuga fechado
no ponto médio. Tudo no quadro *Malha* de Validação › CFD:

- *y⁺ alvo*: o programa calcula e mostra na hora a altura da 1ª célula para o
  Reynolds escolhido (Cf ≈ 0,026·Re^−1/7, u_τ = U∞·√(Cf/2), Δy = y⁺·ν/u_τ), em
  cordas e em mm para a corda informada. Ex.: Re = 2·10⁵, y⁺ = 1 → 1,05·10⁻⁴ c.
- *Domínio [cordas]* (padrão 30): raio da malha a partir do bordo de fuga; a
  esteira vai até a mesma distância.
- *Células na superfície*, *crescimento na normal* (≤ 1,1 para transição; o
  nº de células na normal sai dele) e *crescimento na esteira*.
- *Refino da transição*: faixa de x/c (padrão 0,05–0,80) com mais pontos por
  comprimento (fator 2), onde a transição e a bolha laminar costumam ficar;
  bordas suaves para não criar saltos entre células vizinhas. Na esteira o 1º
  espaçamento é o do bordo de fuga, crescendo pela razão escolhida.
- Antes de rodar aparece o nº de elementos (e das três malhas do GCI).
- *Elementos desejados* + *Ajustar* (ou `--cells N`): calcula células na
  superfície e crescimentos (normal e esteira) para chegar perto do número
  pedido (±1%), escalando as três direções na mesma proporção e mantendo y⁺,
  domínio e refino.
- *Partir de: Fina* = 250 células por face, crescimento 1,05, y⁺ 0,5, refino
  2,5 (~110 mil elementos), a recomendada para transição e bolha laminar.
- *Limites de qualidade*: não ortogonalidade, assimetria equiangular, razão de
  aspecto e crescimento entre células vizinhas, medidos célula a célula; com
  *Não rodar se a malha reprovar*, a polar nem começa. O `checkMesh` do
  OpenFOAM também roda e entra no relatório (ele avisa razão de aspecto > 1000,
  normal com y⁺ ≈ 1).
- *Ver malha e qualidade…* gera a malha sem rodar nada e mostra o domínio
  inteiro, o campo próximo, zooms no bordo de ataque, bordo de fuga, região de
  transição, camada limite junto à parede e esteira, histogramas e mapas de
  qualidade e o espaçamento ao longo da corda.

Padrão (NACA 0012/4412, Re = 2·10⁵): 50 mil elementos (160×2 na superfície,
89×2 na esteira, 101 na normal), não ortogonalidade máx. 39–45°, assimetria
máx. 0,45–0,51, crescimento máx. 1,23–1,25.

**Solver e convergência** (quadro *Solver e convergência*):

- Turbulência que chega ao perfil: sem fonte, k e ω do SST decaem da entrada
  até o perfil. Com *Compensar o decaimento* (padrão), a entrada recebe k e ω
  calculados pela solução analítica do decaimento para a Tu pedida chegar ao
  bordo de ataque (Spalart & Rumsey, 2007); em Tu alta a razão de viscosidade
  sobe quando não há outra solução, e o log avisa. O relatório compara a curva
  teórica com a Tu medida na linha de estagnação.
- Convecção de k, ω, Reθt e γ em 2ª ordem (linearUpwind / limitedLinear) por
  padrão; se divergir, o ângulo é repetido em 1ª ordem e o esquema usado fica
  registrado.
- Resíduos-alvo (escalados) de p, U e turbulência editáveis.
- **Sub-relaxação** (quadro *Sub-relaxação*, dentro de *Solver e
  convergência*, no modo avançado): algoritmo e fatores de U, p, k/ω e
  Reθt/γ, com presets:

  | preset | algoritmo | U | p | k, ω | Reθt, γ |
  |---|---|---|---|---|---|
  | padrão | automático (SIMPLEC; se divergir, SIMPLE clássico) | 0,8 | 0,3 | 0,6 | 0,6 |
  | amortecido | SIMPLE clássico | 0,6 | 0,2 | 0,5 | 0,4 |
  | rápido | SIMPLEC | 0,9 | 0,3 | 0,7 | 0,7 |

  O *amortecido* é para o CL que oscila em α baixo com o `kOmegaSSTLM`: a
  bolha laminar e a transição andam de uma iteração para outra, e relaxar
  mais as equações da transição tira essa oscilação numérica. Se a oscilação
  for física (bolha que desprende), ela continua, e o resultado é a média
  (ou o URANS). No SIMPLEC a pressão não é relaxada; no recuo automático
  para o SIMPLE clássico, U fica ≤ 0,7 e turbulência/transição ≤ 0,5. Os
  fatores entram em `flow.openfoam_relax_*` e `flow.openfoam_algorithm`.
- Parada automática pelos monitores físicos: médias de CL, CD e CM entre as
  duas últimas janelas, com tolerâncias, janela e mínimo de iterações editáveis.
  CL, CD e CM são amostrados a cada 50 iterações e gravados em `monitors.csv`.
- **Transiente (URANS, `pimpleFoam`)**, quadro próprio na aba CFD, parte da
  solução permanente do ângulo:
  - *Rodar URANS*: desligado, nos oscilantes (só onde o permanente não
    estabilizou; `--urans` na linha de comando), nos ângulos listados (ex.:
    `12 14 16`) ou em todos (`flow.openfoam_urans_mode`/`openfoam_urans_alphas`).
  - *Esquema temporal*: `backward` (2ª ordem, padrão; amortece menos a
    oscilação) ou `Euler`.
  - *Velocidade*: preciso (Courant ≤ 1, 1 corrector externo, modo PISO) ou
    rápido (Courant ≤ 4, 3 correctors externos com relaxação).
  - *Parar quando a média estabilizar*: janela = max(2 c/U, 3 períodos da
    oscilação dominante, pela FFT do CL); para quando as médias de CL (±0,005)
    e CD (±2 %) das duas últimas janelas baterem, depois de 6 c/U, e usa a média
    dessas duas janelas. Desligado, roda até o tempo máximo e usa a 2ª metade.
  - O relatório mostra esquema, Courant, janela, f·c/U e se a parada foi
    estatística ou por tempo. Com y⁺ ≈ 1 o passo fica ~10⁻³ c/U: horas por
    ângulo no modo preciso. Número de Courant não se aplica ao SIMPLE
    permanente.

**Vários núcleos por ângulo (MPI).** *Núcleos por ângulo* (ou `--procs N`)
divide a malha (`decomposePar`, método scotch; se faltar, simple) e roda o
solver com `mpirun -np N … -parallel`. Durante a rodada o programa lê os
campos direto dos `processor*`; no fim junta tudo (`reconstructPar`). O total
de núcleos é *ângulos em paralelo × núcleos por ângulo*: num PC de 12 núcleos,
2 × 5 deixa 2 livres. Vale principalmente para a malha *Fina* (~110 mil
elementos), que em 1 núcleo fica lenta.

**OpenFOAM mais novo (recomendado).** O pacote do Ubuntu (v1912) aborta com
qualquer *function object*, então o programa integra CL/CD/CM sozinho a cada
50 iterações. Com a versão da openfoam.com, dentro do Ubuntu do WSL:

```
curl -s https://dl.openfoam.com/add-debian-repo.sh | sudo bash
sudo apt-get install -y openfoam2406-default
```

O programa passa a preferir a versão mais nova instalada e liga sozinho o
`forceCoeffs` (CL, CD e CM a cada iteração, média e parada automática bem
mais precisas) e o `yPlus`, conferindo a integração própria na parede
(`wall_integration_check` em `case_info.json`). Se a instalação recusar os
function objects, o ângulo segue sem eles.

**Campos médios.** `campos.png` e a subaba *Campos* mostram a média dos
instantes da janela da média (o título diz quantos), não um instante solto:
com bolha laminar o SIMPLE oscila, e um instante mostra vórtices que não
existem na média.

**Polar acumulada.** O arquivo `coef_*.txt` junta os ângulos desta rodada com
os já salvos na mesma pasta (rodadas anteriores do mesmo perfil e Reynolds).
Dá para rodar 0° a 8° hoje e 9° a 14° amanhã.

**Estudo de malha (GCI).** *Rodar estudo de malha (GCI)* (ou
`--gci ALFA --gci-ratio 1.4`) roda o ângulo escolhido em três malhas com
refinamento sistemático: a escolhida é a média, a fina tem ×r células em cada
direção e 1ª célula ÷r, a grossa o inverso (Celik et al., 2008 pedem r > 1,3).
Calcula, para CL, CD e CM: ordem aparente p (iteração de ponto fixo),
extrapolação de Richardson, erros relativos, GCI da malha fina (fator de
segurança 1,25), razão assintótica e tipo de convergência. Aferido com o
exemplo do artigo (p = 1,53, φ_ext = 6,1685, GCI = 2,2%). O resultado fica em
`outputs/openfoam/<perfil>_Re<Re>_gci/gci.json` e entra no relatório da polar.

**Relatório completo da simulação.** *Relatório completo da simulação…* (ou
`--report`) monta HTML + PDF com: configuração (física, turbulência na
entrada e no bordo de ataque, condições de contorno, esquemas, solvers,
relaxação, resíduos-alvo, critérios de parada), malha (parâmetros, nº de
elementos, figuras, qualidade, `checkMesh`), y⁺ obtido por ângulo (máx.,
médio, onde, % acima de 1) e ao longo da corda, Tu medida, convergência
(resíduos escalados, monitores e sua estabilidade, URANS e Courant), polar
× XFOIL (mesmos ângulos, Ncrit pela Tu, Mack 1977), Cp e Cf na superfície ×
XFOIL, transição (intermitência γ) e bolhas (sinal de Cf) × XFOIL, GCI,
campos, limitações e referências. Fica em
`outputs/openfoam/<perfil>_Re<Re>/relatorio/`.

**Pasta dos casos.** O OpenFOAM aborta quando o caminho do caso tem espaço
(`fileName::stripInvalid`), como em "Área de Trabalho", e em algumas pastas do
Windows (como `AppData`) o WSL entra na pasta mas não consegue criar arquivos.
Por isso, antes de rodar, o programa testa a pasta configurada
(`flow.openfoam_workdir`, padrão `outputs/openfoam`) criando uma subpasta pelo
Windows e escrevendo nela pelo WSL. Se não der, tenta, nesta ordem: a pasta
pessoal do Linux do WSL (`~/foilguard_openfoam`, vista no Windows como
`\\wsl.localhost\<distribuição>\home\<usuário>\foilguard_openfoam`, que
também deixa o OpenFOAM mais rápido), `C:\FoilGuardStudio\openfoam`,
`%LOCALAPPDATA%\FoilGuardStudio\openfoam` e a pasta temporária. O log diz qual
foi usada. A polar continua em `outputs/coefficients`; se nenhum ângulo der
resultado, nada é gravado.

**Execução.** Um caso por ângulo (o vento gira, a malha não), vários em
paralelo. O OpenFOAM do `apt` roda só na CPU, um núcleo por ângulo: use em
*Ângulos em paralelo* algo perto do número de núcleos físicos menos 1 ou 2.
Para comparar com voo, use turbulência de 0,1% a 0,5%; valores muito baixos
(0,02%) adiam a transição e aumentam as bolhas de separação laminar.

**Velocidade.** Três ajustes encurtam cada ângulo:

- *Parar quando as médias estabilizarem* (ligado por padrão; `openfoam_auto_stop`,
  ou `--no-auto-stop` na linha de comando). A cada instante gravado (50
  iterações) o programa compara a média de CL, CD e CM das últimas 500
  iterações com a das 500 anteriores. Quando CL muda menos de 1,5%, CD menos de
  3% e CM menos de 5% (depois de pelo menos 800 iterações), pede ao
  `simpleFoam` para gravar e parar. O ponto sai como `média estável`. Em Re ≈ 2·10⁵ o SIMPLE quase nunca
  zera os resíduos, porque a bolha laminar oscila; sem essa parada, todo
  ângulo ia até o limite de iterações. *Iterações máx.* passa a ser só o teto.
- O caso começa do escoamento potencial (`potentialFoam`) em vez do campo
  uniforme, o que tira a maior parte do transitório inicial. Se o SIMPLE
  divergir assim (acontece na malha fina), o ângulo é repetido sozinho a partir
  do campo uniforme.
- Sem o segundo passo de pressão (`nNonOrthogonalCorrectors 0`): a malha em C é
  quase ortogonal e o resultado não muda. Cada iteração fica ~25% mais rápida.

Teste (NACA 0021, Re = 2·10⁵, malha normal): α = 6° parou em 1400 iterações
com CL = 0,51 e α = 0° em 1800, contra 4000 antes.

**Processos esquecidos.** Cancelar, um erro ou fechar o programa agora encerra
o `simpleFoam` dentro do WSL, e não só o `wsl.exe`. Antes, o processo Linux
continuava rodando escondido e disputando a CPU com as rodadas seguintes. Ao
começar uma polar, os `simpleFoam` que sobraram de uma rodada anterior da
mesma polar são encerrados. O botão *Encerrar simpleFoam esquecidos no WSL*
encerra todos os que rodam em pastas de casos do programa. Para conferir à
mão: `wsl -e bash -lc "ps -eo pid,etime,args | grep [s]impleFoam"`.

**Cenários salvos.** Ao terminar cada ângulo, o caso é guardado em
`outputs/openfoam/<perfil>_Re<Re>/a±αα.αα/` com a malha, os ajustes, o
instante inicial, o último instante calculado, o `log.simpleFoam`, um
`case.foam` vazio (abra no **ParaView** para linhas de corrente, cortes,
perfis de camada limite, y⁺ etc.) e `campos.png`, com |U|/U∞, Cp e vorticidade
ω·c/U∞ perto do perfil. Em Validação › CFD, a subaba **Campos** lista os casos salvos
(também de rodadas anteriores), mostra os três campos do caso escolhido,
*Ampliar…* abre a figura grande com zoom e *Abrir pasta do caso* abre a pasta.
A vorticidade é calculada pelo programa a partir de U na malha (diferenças
centradas em coordenadas curvilíneas), com escala fixa de ±20 para a esteira e
as camadas cisalhantes ficarem visíveis.

**Progresso.** A subaba *Progresso por ângulo* (ao lado do *Log*) tem uma
barra por ângulo, com o estado (na fila, rodando, convergiu, média estável,
limite de iterações, oscilante, falhou), a iteração atual, o tempo decorrido, o tempo
restante no pior caso (até o limite de iterações; o SIMPLE pode parar antes
ao atingir os resíduos), o maior resíduo inicial e o campo dele, comparado ao
alvo do `residualControl`, e o CL do último instante gravado (a cada
`write_interval` iterações). No fim: CL, CD, CM e o tempo de cada ângulo. Se
um ângulo falha, aparece a mensagem de erro do OpenFOAM. As forças são integradas pelo programa a partir de `p` e `U` na
parede (pressão da célula vizinha e atrito ν·u_t/d, válido com y⁺ ≈ 1), porque
algumas compilações do OpenFOAM abortam ao iniciar qualquer function object
(é o caso do pacote do Ubuntu, v1912). Se a sua instalação aceitar,
`function_objects: true` usa o `forceCoeffs`. CL e CD são a média dos últimos
instantes gravados; um ponto cujo CL varia mais de 2% (mínimo 0,005) entre
eles é marcado `oscilante` e fica fora do arquivo de polar.

**Resultado.** `outputs/coefficients/coef_<perfil>_Re<Re>.txt`, no formato
que a seleção importa, mais o gráfico em `outputs/plots/openfoam/`. *Enviar
polar para a pasta de seleção* (ou `--to-selection`) coloca a polar em
`inputs/profiles_selection`, e ela entra no próximo TOPSIS como qualquer
outra, com o Reynolds lido do nome.

**Custo e aferição.** ~0,1 a 0,2 s por iteração na malha normal, com um núcleo
livre por ângulo; 1000 a 2500 iterações por ângulo com a parada automática. Teste aqui (OpenFOAM v1912, 2 núcleos divididos com
outro processo): NACA 0012 a Re = 2·10⁵ deu CL = 0,51 e CD = 0,011 em α = 4°
após 2600 iterações. Em α = 0° o CL oscilou ±0,03 em torno de zero (bolha
laminar instável no bordo de fuga; o ponto saiu como `oscilante`). A polar
completa não foi rodada aqui por falta de tempo de máquina.

**Limites.** RANS estacionário não converge de verdade em estol profundo: os
pontos aparecem como `oscilante`. A turbulência do escoamento livre (padrão
0,1%) muda bastante a posição da transição; para comparar com XFOIL, use o
Ncrit equivalente (Ncrit 9 ≈ Tu 0,07%).

---

## 24. Estudos da aeronave 3D (interface nova)

Páginas que só existem na interface PySide6. Todas usam a aeronave da
Geometria e, quando precisam, a última análise completa (rodada antes se a
geometria mudou).

### Convergência do VLM

Resolve a aeronave com a malha atual dividida e multiplicada pela razão de
refino (padrão 2: metade, atual e o dobro dos painéis na envergadura e na
corda) e calcula, como no CFD, o GCI de Roache de CL, CDi, Cm, CLα e do ponto
neutro, com o valor extrapolado de Richardson. "Divergente" quer dizer que as
diferenças crescem com o refino: a malha ainda não está na faixa assintótica.

O núcleo dos vórtices é proporcional à largura de cada ferradura (5 %, com
teto de 1 % da corda de referência): com núcleo fixo, o CL subia a cada
refino. A corda usa o *quasi-vortex-lattice* de Lan (vórtice e ponto de
controle em espaçamento de cosseno) e as estações de envergadura são presas às
seções da planta.

### Fuselagem no VLM e esteira alinhada

Em Polar e estabilidade › Modelo do VLM. A fuselagem (comprimento, largura,
posição do nariz e do eixo, na Geometria) entra como uma linha de dipolos de
corpo esbelto: dá o upwash na raiz da asa com α e o sidewash na deriva com β.
O alinhamento da esteira (1 a 3 iterações) faz o primeiro trecho de cada
filamento livre seguir o escoamento local no bordo de fuga até passar da
empenagem, em vez de sair reto na direção do escoamento livre.

O *carry-over* (painéis da asa dentro do corpo) vê só o escoamento livre; o
upwash da parede vale fora do corpo. Com o valor da parede (2 V⊥) o CLα subia
8 %; assim sobe uns 2 %, entre a junção costurada do método de painéis (−4 %)
e a teoria de corpo esbelto (+5 %).

### XFLR5 e AVL

Sobrepõe à polar 3D as polares de avião exportadas pelo XFLR5 (Polars ›
Export) ou qualquer tabela com `alpha`, `CL`, `CD`, `Cm`, e grava a geometria
em `.avl` e no `.xml` de plano do XFLR5.

### Aeroelasticidade e flutter

Laço VLM ↔ viga engastada: as cargas flexionam e torcem a asa, a torção
elástica (e a flexão de um eixo elástico enflechado) muda o ângulo das faixas e
o VLM roda de novo com o CL total fixo em n·W. EI e GJ vêm da longarina
dimensionada na Estrutura (seção prismática: constantes na envergadura, com a
massa dela uniforme) ou são informados e variam com (c/c_raiz)^expoente. A
divergência torcional sai do autovalor de q·C·E·J.

Na mesma página, o **flutter**: modos de viga engastada por elementos finitos
(Euler–Bernoulli em flexão, Saint-Venant em torção; 3 de flexão e 2 de torção
por padrão) acoplados pela inércia do CG da seção fora do eixo elástico,
aerodinâmica de faixas de Theodorsen (parte circulatória escalada pela
inclinação local do VLM) e método p-k. Saem os diagramas V-g e V-f, as formas
dos modos, a velocidade e a frequência de flutter (com a margem sobre VD), a
divergência pelo modelo dinâmico e a **reversão de aileron** (eficácia de
rolamento flexível/rígida pelos modos de torção, com cl_δ e cm_δ de Glauert).
Validado na asa de Goland: 7,88 e 13,86 Hz, flutter a 137 m/s, divergência a
252 m/s.

### Hélice (BEMT / APC)

Elemento de pá com quantidade de movimento e perdas de ponta e de cubo de
Prandtl, na pá genérica de hélice elétrica (fator de corda ajustável) ou na
**tabela da pá** (`r/R, c/R, β°`, ou r e c dimensionais), e leitura dos
`PER3_*.dat` da APC. As seções usam o perfil genérico (com efeito de Reynolds)
ou **polares do perfil da pá** pelo NeuralFoil ou XFOIL em quatro Reynolds em
volta do de 75 % do raio, e cada elemento interpola no Reynolds dele. A
figura "Ao longo da pá" mostra corda, β, Reynolds e α das seções. A forma escolhida (`linear`, `bemt` ou `apc`)
entra no modelo eletromecânico e daí na decolagem, na esteira da hélice e no
torque; o nível segue calibrado pela tração de bancada.

### Otimização e Pareto

O otimizador da configuração aceita a pontuação da competição como expressão
(`carga`, `vazia`, `total`, `envergadura`, `area`, `margem`, `clmax`, `ld`,
`estol`, `v_estol`; funções `min`, `max`, `abs`, `sqrt`, `log`, `exp`). Todas
as avaliações ficam guardadas e formam a frente de Pareto carga útil × margem
estática × envergadura. Com o algoritmo **NSGA-II** (em vez da evolução
diferencial) a busca é multiobjetivo nesses três eixos, com as restrições
pela dominância restrita de Deb; a configuração entregue continua sendo a de
melhor mérito viável.

**Mais rápido.** Cada geração é avaliada em lote: os candidatos rodam em
processos paralelos (Busca › Processos em paralelo; 0 usa os núcleos menos
um) e, antes, um **modelo substituto** (RBF *thin-plate spline* ajustado às
avaliações já feitas, com o erro medido em 20 % dos pontos separados) descarta
os candidatos que ficam piores que a mediana do que já se viu mesmo com duas
vezes esse erro a favor. Ao menos 30 % de cada lote e uma fração aleatória
são sempre avaliados de verdade, e o vencedor é sempre reavaliado com o passo
completo. No caso de teste o NSGA-II fez 82 avaliações em vez de 104 com o
mesmo resultado; na evolução diferencial, cujos candidatos já nascem perto dos
pais, o substituto descarta pouco e o ganho vem dos processos paralelos (1,7×
com 2 núcleos). Em lote, a evolução diferencial só troca a população no fim de
cada geração: num caso de teste o mérito saiu 2 % menor que avaliando um por
vez com o mesmo número de gerações. Para o modo antigo, desligue a pré-triagem
e use 1 processo. O
progresso mostra quantos foram descartados e quanto tempo falta.

**Asa inteira de uma vez.** O botão *Preparar: asa inteira de uma vez* liga
quatro variáveis juntas: torção linear até a ponta, enflechamento, posição do CG
e onde o elevon ou aileron começa. Liga também *Exigir trimagem até o estol* (cada
candidato voa equilibrado; quem fica sem curso perde), a rotação na decolagem e
a *Busca rápida* (malha leve e sem efeito solo). No fim o vencedor e a aeronave
atual passam pela análise completa, e a atual só sai se perder nela. Endplates
acompanham a ponta. *Exigir rolamento* cobra o tempo para 30° na aproximação
(Desempenho em voo) e *Pesar cada candidato* muda a massa vazia com a área, para asa
maior não sair de graça. O CG que sai é uma posição a atingir com bateria e carga.

### Voo real

Página **Validação › Voo real** (`performance/flight_log.py`). Lê o registro de um
voo e calibra o programa com ele.

- **Arquivo**: CSV com tempo, velocidade e altitude (EdgeTX/OpenTX, planilha) ou
  `.log` de texto do ArduPilot. Inclinação e manete melhoram o resultado. Unidades
  entre parênteses no cabeçalho são convertidas (`kmh`, `kts`, `ft`, `rad`).
- **Conta**: a energia que a aeronave ganha ou perde, `ḣ/V + V̇/g`, é `(T − D)/W`.
  Mínimos quadrados robustos acham o arrasto a mais (ΔCD0) e o fator de tração; a
  incerteza vem de reamostragem em blocos de 2 s.
- **Como voar**: uns 10 s de planeio com motor desligado e subidas com motor cheio,
  em ar calmo e em velocidades diferentes. Só com motor, corrige a tração; só
  planando, o arrasto.
- **CLmax**: marque *O voo chegou ao estol* só se estolou em voo lento. Vale o maior
  CL sustentado por 0,3 s.
- **Aplicar** grava o CD0 a mais em Polar de arrasto, o fator em Decolagem e o fator
  do clmax em Polar e estabilidade. *Voltar ao original* tira os dois primeiros.

Num voo sintético com ruído (ΔCD0 = 0,020 e tração a 80 %) o ajuste devolveu
0,0203 e 79 %.

### Robustez e limites do CG

Monte Carlo sobre CG, massa vazia, CD0 e o CL dos perfis (margem, carga útil,
estol, CL/CD), com o **trim pelo VLM em cada amostra** (α e profundor de
trim no CG e na massa sorteados, carga na empenagem horizontal, CDi e CL/CD
trimados; erro de incidência do profundor opcional) e o diagrama de CG: limite dianteiro pela autoridade do profundor
na rotação (Desempenho em voo), traseiro pela margem mínima e o passeio do
Peso e balanceamento.

### Vista 3D e exportação

Vista girável dos painéis coloridos por ΔCp ou cl local, com CG, ponto neutro e
esteira; exporta STL (perfis reais, em mm) e DXF com a planta e as nervuras,
com o furo da longarina, para corte.

### Simulação 6-DOF de decolagem e pouso

Corpo rígido integrado por RK4 com o trem de pouso (definido em Geometria ›
Trem de pouso ou no estudo; três rodas como molas com amortecedor, atrito de rolamento ou de freio e força lateral de pneu
saturada), a polar não linear da análise completa, o efeito solo variando com
a altura (VLM com a imagem do solo em várias alturas) e as derivadas
dinâmicas e de comando do VLM em convenção padrão, com α̇ de verdade (derivada
filtrada de α, Cmα̇ e CLα̇ pelo atraso do downwash). O piloto **adaptativo**
(padrão) faz inversão dinâmica: cancela o momento de arfagem previsto pelas
tabelas, programa a banda com a velocidade, reduz o ganho quando o comando
satura e protege α (0,9 CLmáx) e o ângulo de toque da cauda; o PID de ganhos
fixos continua disponível. O piloto roda na V_R até a atitude pedida e segura a pista com leme e bequilha; no pouso, rampa,
arredondamento e freio. Vento de través e rajada lateral 1−cos. Saem distância
e tempo até sair do chão e até a altura alvo, atitude, α e taxa de arfagem
máximos, desvio lateral, toque da cauda, razão de descida no toque e corrida
de pouso, com a decolagem de ponto de massa para comparar.

### Método de painéis 3D (com espessura)

Fontes e dipolos constantes nas duas faces de cada superfície (formulação de
Dirichlet, como o método 3D do XFLR5), com os perfis de verdade, tampas nas
pontas e esteira de Kutta que segue o eixo x do corpo até depois da empenagem
(para não atravessá-la) e daí o escoamento livre. Dá o Cp nas duas faces, o
efeito da espessura e do arqueamento (sustenta em α = 0, ao contrário do VLM
plano) e, opcionalmente, a fuselagem como corpo de revolução com a **junção
costurada** (a raiz encosta na parede e os vértices do furo do corpo vão para
o laço da raiz; a união fecha a 0,1 %). Uma deriva apoiada no profundor começa
na face de cima dele (corpos sobrepostos quebram a formulação). O VLM de
comparação recebe o α_L0 de cada perfil (mesma curvatura): sem fuselagem os
dois batem em 2 %. Com o **acoplamento viscoso** ligado, cada faixa ganha uma
torção virtual (transpiração) até o cl dela igualar o da polar 2D no ângulo
efetivo: saem o CL viscoso, o estol pela polar e o arrasto de perfil
∫cd·c·dy/S. Validado na esfera (Cp = 1 − 9/4 sen²θ).

### CFD 3D da aeronave

Malha com um STL por superfície (asa, profundor, deriva e fuselagem viram
*patches* próprios, com forças, y⁺ e Cp separados), `blockMesh` e
`snappyHexMesh` com refino na superfície e nas arestas, numa caixa em volta da
aeronave e numa caixa de esteira atrás da asa até depois da empenagem, e
camadas prismáticas com a primeira altura pelo **y⁺ alvo** (placa plana,
`Cf = 0,026 Re^(−1/7)`). `checkMesh` entra no resumo (células, não
ortogonalidade, assimetria). Meio modelo com plano de simetria; com
derrapagem, o modelo inteiro.

O solver segue as lições do CFD 2D: **arranque suave** (upwind e relaxação
baixa nas primeiras iterações, trocando para o esquema final sem parar o caso),
**continuação** (começa no α mais perto de +2° e cada ângulo parte do campo do
vizinho, só com a nova direção na entrada) e **retomada** do próprio caso com
relaxação menor se o CL ainda oscila. `forceCoeffs` total e por superfície,
`yPlus` (com aviso se ficar longe do alvo) e a pressão na asa, de onde sai o
Cp em três seções, comparado ao método de painéis no mesmo α. Opcionalmente,
o **GCI** do mesmo α em três malhas de fundo (razão 1,5). A página mostra ao
vivo os resíduos e o CL do ângulo em andamento. Usa o mesmo OpenFOAM do CFD
2D (WSL no Windows).

## Créditos e referências

- **XFOIL** — Mark Drela, MIT. <https://web.mit.edu/drela/Public/web/xfoil/>
- Hwang, C.L.; Yoon, K. *Multiple Attribute Decision Making*, 1981 — TOPSIS
- Diakoulaki, D. et al. *Determining objective weights in multiple criteria
  problems: the CRITIC method*, 1995
- Kulfan, B.M. *Universal Parametric Geometry Representation Method*, AIAA
  Journal of Aircraft, 2008 — CST
- Storn, R.; Price, K. *Differential Evolution*, 1997
- Deb, K. et al. *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II*,
  IEEE Trans. Evolutionary Computation, 2002
- Hicks, R.; Henne, P. *Wing Design by Numerical Optimization*, 1978
- Sharpe, P. *NeuralFoil: An airfoil aerodynamics analysis tool using
  physics-informed machine learning*, 2023 — modelo substituto do pré-filtro
