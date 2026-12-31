# Run all loops in one R process. Input integer keys fit exactly in int32.
readkey <- function(file) {
    bytes <- file.info(file)$size
    parts <- readBin(file, integer(), n=bytes/4)
    stopifnot(.Platform$endian=="little", all(parts[seq(2,length(parts),2)]==0L))
    parts[seq(1,length(parts),2)]
}
q <- readkey("day.bin")
g <- readkey("industry.bin")
x <- readBin("ret.bin", double(), n=length(q))
events <- readkey("events.bin")
sizes <- matrix(readkey("sizes.bin"),nrow=2)
groups <- split(q,g)
quotes <- split(events,rep(seq_len(ncol(sizes)),sizes[2,]))
values <- split(x,g)

# R reserves INT_MIN for NA. Compute unsigned XOR in halves and wrap
# multiplication before any product exceeds 53 significant bits.
xor32 <- function(a,b) {
    bitwXor(a %% 65536,b %% 65536) + 65536*bitwXor(floor(a/65536),floor(b/65536))
}
mul <- function(x,k) ((x %% 65536)*k + 65536*floor(x/65536)*(k %% 65536)) %% 2^32
mix <- function(x) {
    x <- mul(xor32(x,floor(x/65536)),0x7feb352d)
    x <- mul(xor32(x,floor(x/32768)),0x846ca68b)
    xor32(x,floor(x/65536))
}
radix <- function() {
    h <- mix(g)
    mix(xor32((h*128) %% 2^32 + floor(h/2^25),q))
}
join <- function(t,r,mode) {
    if (mode!="forward") {
        j <- findInterval(t,r)
        a <- t-r[pmax.int(1L,j)]
        a[j==0L] <- Inf
    }
    if (mode!="backward") {
        k <- findInterval(t,r,left.open=TRUE)+1L
        b <- r[k]-t
        b[is.na(b)] <- Inf
    }
    if (mode=="forward") {j <- k; a <- b}
    if (mode=="nearest") {use <- b<a; j[use] <- k[use]; a[use] <- b[use]}
    j[a>5] <- 0L
    j-1L
}
rolling <- function(t,v) {
    s <- c(0,cumsum(v))
    s[1L+findInterval(t,t)]-s[1L+findInterval(t-30L,t,left.open=TRUE)]-v
}
for (mode in c("backward","forward","nearest","rolling","radix")) {
    run <- switch(mode,radix=radix,
        rolling=function() unlist(Map(rolling,groups,values),use.names=FALSE),
        function() unlist(Map(join,groups,quotes,MoreArgs=list(mode=mode)),use.names=FALSE))
    result <- run()
    for (i in seq_len(9)) {
        start <- Sys.time()
        result <- run()
        elapsed <- as.numeric(difftime(Sys.time(),start,units="secs"))
        cat(sprintf("%.0f\n",elapsed*1e9))
    }
    writeBin(as.double(result),paste0("r-",mode))
}
