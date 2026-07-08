# ADR-001: Escolha do Dataset

## Status

Aceito

## Contexto

O Tech Challenge Fase 2 exige um dataset público com pelo menos 10.000 interações usuário-item para treinar e avaliar um sistema de recomendação de produtos. A escolha precisa balancear reprodutibilidade, volume, metadados enriquecidos e proximidade com o domínio de e-commerce.

## Decisão

Utilizar o dataset **MovieLens 100K/1M** como dataset principal do projeto.

## Alternativas Consideradas

- **MovieLens 100K/1M**: ratings explícitos, metadados de usuários e filmes, fácil download, amplamente documentado.
- **RetailRocket**: dados reais de e-commerce (view/addtocart/transaction), mas maior volume e menos estável para reprodução acadêmica.
- **Geração sintética**: controlável, mas não reflete comportamento real de usuários.

## Consequências

- **Positivas**: reprodutibilidade garantida, dataset enxuto, metadados suficientes para EDA e features.
- **Negativas**: domínio é filmes, não produtos físicos de e-commerce; será enquadrado como recomendação de produtos/filmes.

## Decisores

Humberto Sena Santos
