library(mvtnorm)

set.seed(123)

N=300 # number of training points
M=3000 # number of test points
D=2 # number of dimensions
tr <- matrix(nrow=N, ncol=D+1) # training data
te <- matrix(nrow=M, ncol=D+1) # test data
B <- 10 # number of bootstrap samples
pte <- matrix(nrow=M,ncol=B) # class predictions for the test data from
# the individual predictors

# producing the training data
mu1<-c(0,0)
Sigma1 <- matrix(c(5,1,1,5),D,D)
dat1<-rmvnorm(n = 1100, mu1, Sigma1)
mu2<-c(4,6)
Sigma2 <- matrix(c(5,-1,-1,5),D,D)
dat2<-rmvnorm(n = 1100, mu2, Sigma2)
mu3<-c(7,2)
Sigma3 <- matrix(c(3,2,2,3),D,D)
dat3<-rmvnorm(n = 1100, mu3, Sigma3)
plot(dat1,xlim=c(-10,15),ylim=c(-10,15))
points(dat2,col="red")
points(dat3,col="blue")
tr[1:100,]<-c(dat1[1:100,],rep(1,100))
tr[101:200,]<-c(dat2[1:100,],rep(2,100))
tr[201:300,]<-c(dat3[1:100,],rep(3,100))
te[1:1000,]<-c(dat1[101:1100,],rep(1,1000))
te[1001:2000,]<-c(dat2[101:1100,],rep(2,1000))
te[2001:3000,]<-c(dat3[101:1100,],rep(3,1000))

K=3 # number of classes
pi <- vector(length=K) # mixing coefficients
mu <- matrix(nrow=K, ncol=D) # class conditional means
Sigma <- array(dim=c(D,D,K)) # class conditional covariances
p <- matrix(nrow=M, ncol=K) # posterior class probabilities

# returns the mode/majority of a vector
getmode <- function(v) {
  uniqv <- unique(v)
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

# Task 1: generative model -> discriminative classifier

# Learn the generative model p(x, y) = p(y) p(x | y) by maximum likelihood:
#   pi_k    = N_k / N
#   mu_k    = mean of the class-k points
#   Sigma_k = (1/N_k) * sum (x - mu_k)(x - mu_k)^T   (ML estimate)
fit_generative <- function(data) {
  n <- nrow(data)
  for (k in 1:K) {
    xk <- data[data[, D+1] == k, 1:D, drop = FALSE]
    nk <- nrow(xk)
    pi[k] <<- nk / n
    mu[k, ] <<- colMeans(xk)
    centered <- sweep(xk, 2, mu[k, ])
    Sigma[, , k] <<- t(centered) %*% centered / nk
  }
}

# Turn it into a discriminative model with Bayes' theorem:
#   p(y = k | x) = pi_k N(x | mu_k, Sigma_k) / sum_j pi_j N(x | mu_j, Sigma_j)
# and predict the class with the highest posterior probability.
predict_generative <- function(x) {
  for (k in 1:K) {
    p[, k] <<- pi[k] * dmvnorm(x, mean = mu[k, ], sigma = Sigma[, , k])
  }
  p <<- p / rowSums(p)
  apply(p, 1, which.max)
}

fit_generative(tr)
pred_single <- predict_generative(te[, 1:D])
err_single <- mean(pred_single != te[, D+1])
cat("Task 1 - single model test error rate:", err_single, "\n")


# Task 2: bagging with B base discriminative models

for (b in 1:B) {
  idx <- sample(1:N, N, replace = TRUE)   # bootstrap sample of the training data
  fit_generative(tr[idx, ])
  pte[, b] <- predict_generative(te[, 1:D])
}

pred_bag <- apply(pte, 1, getmode)        # majority vote
err_bag <- mean(pred_bag != te[, D+1])
cat("Task 2 - bagged model (B =", B, ") test error rate:", err_bag, "\n")

# individual bootstrap models, for comparison
err_each <- colMeans(pte != te[, D+1])
cat("Error of each bootstrapped model:", round(err_each, 4), "\n")


