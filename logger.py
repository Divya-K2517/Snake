import csv, time

#will log each run of the snake game to a csv file, so that we can analyze the results later
class RunLog:
    def __init__(self, path="run1.csv"):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["episode", "score", "length","total_reward", "steps",
                         "epsilon", "avg_loss", "died_by"])
        self.t0 = time.time()

    def log(self, episode, score, length, total_reward, steps, epsilon, avg_loss, died_by):
        self.w.writerow([episode, score, length, total_reward, steps,
                         round(epsilon, 4), round(avg_loss, 5), died_by])
        self.f.flush()   # write to disk now, don't wait for the file to close