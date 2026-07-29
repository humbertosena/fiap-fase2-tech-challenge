# ML Canvas — Sistema de Recomendação de Produtos (FIAP Fase 2)

## 1. Visão do Projeto

Construir um sistema de recomendação de produtos (filmes) capaz de sugerir itens relevantes aos usuários com base em suas interações históricas, aumentando o engajamento, a descoberta de catálogo e a conversão.

## 2. Problema de Negócio

Em plataformas de e-commerce e streaming, os usuários frequentemente não encontram produtos/filmes alinhados aos seus interesses. Um sistema de recomendação personalizado reduz a fricção de descoberta, melhora a experiência do usuário e potencializa métricas de negócio como CTR (click-through rate), tempo de sessão e receita.

## 3. Objetivo de Machine Learning

Prever a relevância de um item para um usuário e retornar um ranking top-K de produtos que maximize as chances de interação positiva (ex.: avaliação alta, clique, visualização).

## 4. Usuários e Stakeholders

- **Usuários finais**: consumidores da plataforma que recebem recomendações personalizadas.
- **Product Managers**: acompanham métricas de engajamento e conversão.
- **Cientistas/Engenheiros de ML**: desenvolvem, avaliam e operam o modelo.
- **Equipe de Operações/Infra**: garante disponibilidade, escalabilidade e governança.

## 5. Dados de Entrada

- Interações usuário-item (ratings, visualizações, compras).
- Metadados de itens (título, gênero, categoria).
- Metadados de usuários (idade, gênero, ocupação, localização).

**Dataset de exemplo**: MovieLens 100K/1M — ratings de filmes com metadados de usuários e itens.

## 6. Saída do Modelo

- Ranking top-K de itens recomendados para cada usuário.
- Score de relevância por par usuário-item.
- Identificador da versão do modelo em produção.

## 7. Métricas de Negócio

- Aumento do CTR das recomendações.
- Aumento do tempo de sessão.
- Taxa de conversão (visualização/compra).
- Cobertura de catálogo (diversidade das recomendações).

## 8. Métricas de ML

- Precision@K
- Recall@K
- NDCG@K
- MAP@K
- Hit Rate@K

## 9. Dados de Treinamento

- Histórico de interações usuário-item (train/test split temporal ou aleatório).
- Features numéricas e categóricas de usuários e itens.
- Matriz esparsa de interações para baselines.

## 10. Features

- Identificadores de usuário e item (embeddings treináveis).
- Histórico de interações do usuário.
- Gêneros/categorias dos itens.
- Estatísticas agregadas (média de rating do item, popularidade).

## 11. Modelo

- Modelo principal: rede neural MLP com embeddings de usuários e itens (PyTorch).
- Baselines: Popular, Random e SVD (Scikit-Learn).
- Seleção final via comparação de métricas no MLflow.

## 12. Infraestrutura e Pipeline

- DVC para versionamento de dados e pipeline reproduzível.
- MLflow para tracking de experimentos e Model Registry.
- FastAPI para servir inferências.
- Docker multi-stage para empacotamento.
- Kubernetes para orquestração (bônus).

## 13. Riscos e Mitigações

| Risco | Mitigação |
|---|---|
| Dataset indisponível | Fallback para MovieLens mirror ou geração sintética controlada. |
| Cold start de novos usuários | Usar recomendações por popularidade ou conteúdo até acumular interações. |
| Viés de popularidade | Incluir métricas de cobertura e diversidade na avaliação. |
| Treinamento lento | Subamostrar dados e manter MLP enxuto; usar CPU otimizada. |
| Derrubada da API | Health checks, readiness probes e rollback via Model Registry. |

## 14. Plano de Deployment

1. Treinamento e avaliação via pipeline DVC.
2. Registro do melhor modelo no MLflow Model Registry (Staging → Production).
3. Containerização com Docker.
4. Deploy da API FastAPI via Docker Compose ou Kubernetes.
5. Testes de smoke e monitoramento contínuo.

## 15. Monitoramento e Manutenção

- Tracking de métricas de ML por versão do modelo.
- Alertas de drift de dados e de performance.
- Retreinamento periódico ou sob demanda.
- Logs estruturados e tracing das requisições da API.
